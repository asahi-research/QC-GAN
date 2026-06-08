import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn

torch.manual_seed(0)
from models.generator import QuaternionGenerator, count_parameters, format_params
from core_qnn.quaternion_layers import QuaternionConv, QuaternionLinear

cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   'configs/QC-GAN-35k.yaml')
model = QuaternionGenerator(cfg).eval()

total, trainable = count_parameters(model)
print(f"PARAMS total = {total:,} ({format_params(total)})")
for name, comp in [("Encoder", model.encoder),
                   ("Bottleneck", model.bottleneck if model.use_bottleneck else None),
                   ("MaskDecoder", model.mask_decoder),
                   ("ComplexDecoder", model.complex_decoder)]:
    if comp is not None:
        t, _ = count_parameters(comp)
        print(f"   {name:15s}: {t:,}")

# ---- inputs for 1 second of 16k audio ----
sr, hop, n_fft = 16000, 100, 400
dur = 1.0
T = int(sr*dur)//hop + 1   # 161
Fb = n_fft//2 + 1          # 201
x = torch.randn(1, 4, T, Fb)
mag = torch.randn(1, 1, Fb, T).abs()
phase = torch.randn(1, 1, Fb, T)
print(f"\ninput: T={T}, F={Fb}  (duration {dur}s)")

# ---- analytical per-layer real-MAC counter ----
acc = {"q": 0, "real": 0}

def qconv_hook(m, inp, out):
    out_q, in_q = m.out_channels, m.in_channels  # already //4
    ks = m.kernel_size
    kprod = 1
    if isinstance(ks, (tuple, list)):
        for kk in ks: kprod *= kk
    else:
        kprod = ks
    B = out.shape[0]
    spatial = 1
    for d in out.shape[2:]:
        spatial *= d
    acc["q"] += B * (4*out_q) * (4*in_q) * kprod * spatial

def qlin_hook(m, inp, out):
    in_f, out_f = m.in_features, m.out_features  # //4
    N = 1
    for d in out.shape[:-1]:
        N *= d
    acc["q"] += N * (4*in_f) * (4*out_f)

def conv2d_hook(m, inp, out):
    B = out.shape[0]
    spatial = 1
    for d in out.shape[2:]:
        spatial *= d
    kprod = 1
    for kk in m.kernel_size: kprod *= kk
    acc["real"] += B * m.out_channels * (m.in_channels // m.groups) * kprod * spatial

hooks = []
for mod in model.modules():
    if isinstance(mod, QuaternionConv):
        hooks.append(mod.register_forward_hook(qconv_hook))
    elif isinstance(mod, QuaternionLinear):
        hooks.append(mod.register_forward_hook(qlin_hook))
    elif isinstance(mod, nn.Conv2d):
        hooks.append(mod.register_forward_hook(conv2d_hook))

with torch.no_grad():
    y = model(x, mag, phase)
for h in hooks:
    h.remove()
print("forward OK, output shapes:", [tuple(t.shape) for t in y])

rq, rr = acc["q"], acc["real"]
real_total = rq + rr
qmac_total = rq/16 + rr
print("\n===== ANALYTICAL (weight layers: conv + linear) =====")
print(f"  real MAC, quaternion layers : {rq/1e9:.4f} G")
print(f"  real MAC, real-valued convs : {rr/1e9:.4f} G")
print(f"  REAL MAC total              : {real_total/1e9:.4f} G")
print(f"  qMAC total (q/16 + real)    : {qmac_total/1e9:.4f} G")
print(f"  ratio  real / qMAC          : {real_total/max(qmac_total,1):.2f}x")

# ---- authoritative aten-level count (incl. attention matmuls) ----
try:
    from torch.utils.flop_counter import FlopCounterMode
    # calibrate: does it report MACs or 2x?
    linc = nn.Linear(128, 128, bias=False)
    with FlopCounterMode(display=False) as fc:
        linc(torch.randn(1, 128))
    cal = fc.get_total_flops()
    factor = 1.0
    if cal == 128*128:
        unit = "counts MACs"
    elif cal == 2*128*128:
        unit = "counts 2xMAC (FLOPs)"; factor = 0.5
    else:
        unit = f"calib={cal} (unexpected)"
    print(f"\n[FlopCounterMode calibration] {cal} -> {unit}")
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            model(x, mag, phase)
    fct = fc.get_total_flops()
    print(f"  FlopCounterMode raw   : {fct/1e9:.4f} G")
    print(f"  -> REAL MAC (dispatch): {fct*factor/1e9:.4f} G   (includes attention matmuls, norms)")
except Exception as e:
    print("FlopCounterMode unavailable:", repr(e))

print("\n===== compare to paper's reported 0.22 G =====")
print(f"  if 0.22G was qMAC -> real ~ {0.22*16:.2f} G (naive x16)")
print(f"  measured real/qMAC ratio = {real_total/max(qmac_total,1):.2f}")
print(f"  => real for 1s = {real_total/1e9:.3f} G ; qMAC for 1s = {qmac_total/1e9:.3f} G")
