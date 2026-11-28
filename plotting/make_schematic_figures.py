"""Generate 4 authentic, publication-grade JCP/SIAM principle figures (Figs. 1-4).

Design philosophy:
- Restrained academic ink palette (charcoal, slate, navy, brick, teal, ochre) on pure white.
- Zero PPT/AI infographic clichés (no pastel bubble stacks, no circled badge numbers).
- Grounded in real computed numerical objects (Roe M=6 steady shock profile, dominant Nyquist
  eigenvector localization, pressure-jump sensor support, true block-tridiagonal matrix anatomy,
  exact linear-solve budgets, and complex-plane real-part projection geometry).
"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import eig
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
FIGS = ROOT / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / 'core'))
sys.path.insert(0, str(ROOT / 'experiments'))
import flux as mflux
import exp2_cross_flux_roe as roe_mod

# Zero-warning CJK + STIX scientific typography
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Songti SC', 'Noto Sans CJK SC', 'DejaVu Sans'],
    'mathtext.fontset': 'stix',
    'mathtext.default': 'regular',
    'axes.unicode_minus': False,
    'font.size': 8.4,
    'axes.labelsize': 8.6,
    'axes.titlesize': 9.0,
    'axes.linewidth': 0.75,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.1,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
})

# Restrained JCP / SIAM print palette
INK = '#1E242B'
SLATE = '#57606A'
MUTED = '#8C959F'
GRID_C = '#DCE2E8'
NAVY = '#1D4E89'
BRICK = '#B83A2D'
TEAL = '#1E7F5C'
OCHRE = '#B8741E'
PURPLE = '#664B8A'

TINT_BLUE = '#F2F6FA'
TINT_RED = '#FBF3F1'
TINT_TEAL = '#F1F8F5'
TINT_OCHRE = '#FCF7EE'
TINT_GRAY = '#F6F8FA'


def save_fig(fig, name):
    fig.savefig(FIGS / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(FIGS / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Generated {name}.png/.pdf', flush=True)


def arrow(ax, p0, p1, color=INK, lw=1.0, ls='-', rad=0.0, ms=9.5, zorder=5):
    arr = FancyArrowPatch(
        p0, p1,
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle='-|>',
        mutation_scale=ms,
        color=color,
        lw=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def load_roe_m6_spatial_profiles():
    """Extract genuine Roe M=6 (Nx=64) shock density, sensor sigma_i, and dominant Nyquist
    compression eigenvector amplitude ||r_{*,i}||_2."""
    z = np.load(DATA / 'roe_base_M6_N64.npz')
    U = z['U']
    inflow = z['inflow']
    dx = float(z['dx'])
    n = len(U)
    x = (np.arange(n) + 0.5) * dx

    rho, _, _, p = mflux.prim(U)
    _, _, _, pL = mflux.prim(inflow)
    p_ext = np.concatenate(([pL], p, [p[-1]]))
    jp_l = ((p_ext[1:-1] - p_ext[:-2]) / (p_ext[1:-1] + p_ext[:-2])) ** 2
    jp_r = ((p_ext[2:] - p_ext[1:-1]) / (p_ext[2:] + p_ext[1:-1])) ** 2
    sig = np.tanh((jp_l + jp_r) / 0.05)

    co = roe_mod.roe_components(U, inflow, dx, eps_ent=0.15)
    dy = 1.0 / 32.0
    A_pi = roe_mod.roe_symbol(co, np.pi, dy, 0.0, weights=(0.5, 0.25))
    c_idx = np.array([4 * i + k for i in range(n) for k in (0, 1, 3)])
    C0 = A_pi[np.ix_(c_idx, c_idx)]
    vals, rs = eig(C0)
    j = int(np.argmax(vals.real))
    r_star = rs[:, j].reshape(n, 3)
    r_amp = np.linalg.norm(r_star, axis=1)
    r_amp = r_amp / np.max(r_amp)
    rho_norm = rho / rho[-1]
    x_shock = float(x[int(np.argmax(r_amp))])
    return x, rho_norm, r_amp, sig, x_shock


def fig_s1_domain_and_symbols():
    """Fig. 1: 2x2 JCP figure combining physical-space shock setup & genuine spatial localization
    (left column) with wavenumber-space Fourier symbols & near-Nyquist asymptotics (right column)."""
    x, rho_norm, r_amp, sig, x_shock = load_roe_m6_spatial_profiles()

    fig, axs = plt.subplots(
        2, 2, figsize=(9.0, 5.35),
        gridspec_kw={'width_ratios': [1.05, 1.08], 'height_ratios': [1.0, 1.05],
                     'wspace': 0.30, 'hspace': 0.36}
    )

    # ---- Panel (a): Minimalist 2D planar shock domain & Nyquist odd-even mode ----
    ax = axs[0, 0]
    ax.set_xlim(-0.24, 1.24)
    ax.set_ylim(-0.20, 1.18)
    ax.axis('off')
    ax.set_title('(a) 二维平面激波计算域与 Nyquist 奇偶模态', loc='left', pad=4, color=INK, fontweight='bold')

    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, fc='white', ec=INK, lw=1.0, zorder=2))
    ax.add_patch(Rectangle((0.0, 0.0), x_shock, 1.0, fc=TINT_BLUE, ec='none', alpha=0.55, zorder=0))
    ax.add_patch(Rectangle((x_shock, 0.0), 1.0 - x_shock, 1.0, fc=TINT_GRAY, ec='none', alpha=0.7, zorder=0))
    for gx in np.linspace(0.0, 1.0, 17)[1:-1]:
        ax.plot([gx, gx], [0.0, 1.0], color=GRID_C, lw=0.45, zorder=1)
    for gy in np.linspace(0.0, 1.0, 9)[1:-1]:
        ax.plot([0.0, 1.0], [gy, gy], color=GRID_C, lw=0.45, zorder=1)

    band_w = 0.075
    ax.add_patch(Rectangle((x_shock - band_w / 2, 0.0), band_w, 1.0,
                           fc=BRICK, ec='none', alpha=0.14, zorder=1.5))
    ax.plot([x_shock, x_shock], [0.0, 1.0], color=INK, lw=1.25, ls='--', zorder=3, alpha=0.7)

    ys_cell = np.linspace(0.0625, 0.9375, 8)
    xs_pert = [x_shock + (0.042 if k % 2 == 0 else -0.042) for k in range(len(ys_cell))]
    ax.plot(xs_pert, ys_cell, color=BRICK, lw=1.35, marker='o', ms=3.0, mfc='white', mec=BRICK, zorder=4)
    for k, (xp, yp) in enumerate(zip(xs_pert, ys_cell)):
        sgn = '+' if k % 2 == 0 else '−'
        off = 0.048 if k % 2 == 0 else -0.048
        ax.text(xp + off, yp, sgn, ha='center', va='center', fontsize=6.8,
                color=BRICK if k % 2 == 0 else NAVY, fontweight='bold', zorder=5)

    arrow(ax, (0.07, 0.50), (0.28, 0.50), color=NAVY, lw=1.35, ms=10)
    ax.text(0.19, 0.66, '上游超声速\n$U_L\\;(M>1)$', ha='center', va='center', fontsize=7.5, color=NAVY)
    arrow(ax, (0.72, 0.50), (0.91, 0.50), color=SLATE, lw=1.25, ms=10)
    ax.text(0.81, 0.66, '下游亚声速\n$U_R$', ha='center', va='center', fontsize=7.5, color=INK)

    ax.text(-0.12, 0.50, '固定入流\n$U_0=U_L$\n$z_0=0$', ha='center', va='center', fontsize=6.9, color=SLATE)
    ax.text(1.12, 0.50, '复制出流\n$U_{N_x+1}=U_{N_x}$\n$z_{N_x+1}=z_{N_x}$', ha='center', va='center', fontsize=6.9, color=SLATE)

    ax.plot([x_shock - band_w / 2, x_shock + band_w / 2], [1.055, 1.055], color=BRICK, lw=1.2)
    ax.plot([x_shock - band_w / 2, x_shock - band_w / 2], [1.03, 1.08], color=BRICK, lw=1.0)
    ax.plot([x_shock + band_w / 2, x_shock + band_w / 2], [1.03, 1.08], color=BRICK, lw=1.0)
    ax.text(x_shock, 1.13, '激波层 ($\\sigma_i \\approx 1$) 与奇偶扰动 ($\\theta=\\pi$)',
            ha='center', va='center', fontsize=7.2, color=BRICK)

    # Periodicity text cleanly separated from coordinate triad
    ax.text(0.55, -0.11, '横向周期边界：$z_{i,j}=\\hat{z}_i e^{\\mathrm{i}j\\theta}$；相邻行反号（周期 $2\\Delta y$）',
            ha='center', va='center', fontsize=7.0, color=SLATE)
    arrow(ax, (-0.21, -0.13), (-0.11, -0.13), color=INK, lw=0.85, ms=6.5)
    arrow(ax, (-0.21, -0.13), (-0.21, -0.01), color=INK, lw=0.85, ms=6.5)
    ax.text(-0.095, -0.13, '$x$', va='center', fontsize=7.2, color=INK)
    ax.text(-0.21, 0.02, '$y$', ha='center', fontsize=7.2, color=INK)

    # ---- Panel (b): Real Roe M=6 spatial localization alignment ----
    ax = axs[1, 0]
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.axvspan(x_shock - 1.5 / 64, x_shock + 1.5 / 64, color=BRICK, alpha=0.09, zorder=0)
    ax.plot(x, rho_norm, color=INK, ls='--', lw=1.15, label=r'稳态密度 $\bar{\rho}_i/\rho_R$', zorder=2)
    ax.fill_between(x, 0.0, r_amp, color=NAVY, alpha=0.16, zorder=1)
    ax.plot(x, r_amp, color=NAVY, lw=1.45, label=r'奇偶模态 $\|r_{\star,i}\|_2/\max$', zorder=3)
    ax.plot(x, sig, color=BRICK, lw=1.25, marker='o', ms=2.5, markevery=1,
            mfc='white', mec=BRICK, mew=0.85, label=r'局部传感器 $\sigma_i$', zorder=4)
    ax.annotate('仅 3 格激活（4.7%）\n精准覆盖奇偶模态支撑',
                xy=(x_shock + 0.026, 0.86), xytext=(0.62, 0.56),
                ha='left', va='center', fontsize=7.1, color=BRICK,
                arrowprops=dict(arrowstyle='-|>', color=BRICK, lw=0.85, mutation_scale=8))
    ax.text(0.03, 0.34, '远场光滑区\n$\\sigma_i \\leq 10^{-28}$', fontsize=6.9, color=SLATE)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.04, 1.18)
    ax.set_xlabel(r'无量纲法向坐标 $x$')
    ax.set_ylabel('归一化剖面与幅值')
    ax.set_title('(b) 激波剖面、奇偶模态与传感器对齐（Roe, $M=6$）',
                 loc='left', pad=4, color=INK, fontweight='bold')
    ax.grid(True, color=GRID_C, lw=0.5, alpha=0.7)
    ax.legend(loc='upper left', frameon=False, fontsize=6.9, handlelength=1.8, labelspacing=0.35)

    # ---- Panel (c): Full-wavenumber Fourier symbols g_w(theta) ----
    ax = axs[0, 1]
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    th = np.linspace(0.0, np.pi, 400)
    specs = [
        (r'$D_y^{(2)}$ ($p=1$)', np.sin(th), NAVY, '--', 1.3),
        (r'$D_y^{(4)}$ ($p=1$)', (4/3)*np.sin(th) - (1/6)*np.sin(2*th), OCHRE, '-.', 1.25),
        (r'$D_y^{(6)}$ ($p=1$)', (3/2)*np.sin(th) - (3/10)*np.sin(2*th) + (1/30)*np.sin(3*th), PURPLE, ':', 1.45),
        (r'$D_y^{(2)}\!\circ\!\mathcal{F}_y$ ($p=3$)', np.sin(th)*(np.cos(th/2)**2), BRICK, '-', 1.6),
        (r'$D_y^{(2)}\!\circ\!\mathcal{F}_y^2$ ($p=5$)', np.sin(th)*(np.cos(th/2)**4), TEAL, '-', 1.55),
    ]
    ax.axvspan(0.75, 1.0, color=TINT_RED, alpha=0.85, zorder=0)
    for lab, yv, col, ls, lw in specs:
        ax.plot(th / np.pi, yv, color=col, ls=ls, lw=lw, label=lab)
    ax.scatter([1.0], [0.0], color=INK, s=18, zorder=6)
    ax.text(0.875, 1.68, '近 Nyquist\n频段', ha='center', va='top', fontsize=6.9, color=BRICK)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(-0.04, 1.78)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel(r'无量纲横向波数 $\theta/\pi$')
    ax.set_ylabel(r'中心耦合符号 $g_{\mathbf{w}}(\theta)$')
    ax.set_title('(c) 横向中心模板谱系的 Fourier 符号', loc='left', pad=4, color=INK, fontweight='bold')
    ax.grid(True, color=GRID_C, lw=0.5, alpha=0.7)
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, edgecolor='none', facecolor='white',
              fontsize=6.75, handlelength=1.75, labelspacing=0.26, borderpad=0.2)

    # ---- Panel (d): Log-log near-Nyquist asymptotics g_w(pi - delta) vs delta/pi ----
    ax = axs[1, 1]
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    dlt = np.logspace(np.log10(np.pi / 256), np.log10(np.pi / 4), 200)
    th_d = np.pi - dlt
    d_specs = [
        (np.abs((3/2)*np.sin(th_d) - (3/10)*np.sin(2*th_d) + (1/30)*np.sin(3*th_d)), PURPLE, ':', 1.45),
        (np.abs((4/3)*np.sin(th_d) - (1/6)*np.sin(2*th_d)), OCHRE, '-.', 1.25),
        (np.abs(np.sin(th_d)), NAVY, '--', 1.3),
        (np.abs(np.sin(th_d)*(np.cos(th_d/2)**2)), BRICK, '-', 1.6),
        (np.abs(np.sin(th_d)*(np.cos(th_d/2)**4)), TEAL, '-', 1.55),
    ]
    for yv, col, ls, lw in d_specs:
        ax.loglog(dlt / np.pi, yv, color=col, ls=ls, lw=lw)

    # Clean non-overlapping direct slope labels
    ax.annotate(r'标准中心族 $\sim c_1\delta$ ($p=1$)' + '\n' + r'$D_y^{(6)}>D_y^{(4)}>D_y^{(2)}$',
                xy=(0.010, 0.033), xytext=(0.0048, 1.5e-3),
                ha='left', va='center', fontsize=6.8, color=NAVY,
                arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=0.8, mutation_scale=7.5))
    ax.text(0.022, 6.5e-5, r'$D_y^{(2)}\!\circ\!\mathcal{F}_y \sim \frac{1}{4}\delta^3$' + '\n' + r'（$2p=6$）',
            fontsize=6.8, color=BRICK, ha='left', va='top')
    ax.text(0.048, 4.5e-7, r'$D_y^{(2)}\!\circ\!\mathcal{F}_y^2 \sim \frac{1}{16}\delta^5$' + '\n' + r'（$2p=10$）',
            fontsize=6.85, color=TEAL, ha='left', va='top')

    ax.set_xlim(np.pi / 280 / np.pi, 0.28)
    ax.set_ylim(1e-11, 4.0)
    ax.set_xlabel(r'距 Nyquist 端点距离 $\delta/\pi = (\pi-\theta)/\pi$')
    ax.set_ylabel(r'近端点耦合幅值 $|g_{\mathbf{w}}(\pi-\delta)|$')
    ax.set_title('(d) 近 Nyquist 渐近消失阶数（双对数标度）', loc='left', pad=4, color=INK, fontweight='bold')
    ax.grid(True, which='major', color=GRID_C, lw=0.5, alpha=0.7)

    save_fig(fig, 'fig1_domain_and_symbols')


def fig_s2_subspace_coupling():
    """Fig. 2: Authentic block-sparsity matrix anatomy (left) + minimalist TikZ signal-flow diagram (right)."""
    fig, axs = plt.subplots(
        1, 2, figsize=(9.0, 3.9),
        gridspec_kw={'width_ratios': [0.92, 1.18], 'wspace': 0.14}
    )

    # ---- Panel (a): True-proportion block-sparsity matrix anatomy ----
    ax = axs[0]
    ax.set_xlim(-0.22, 1.06)
    ax.set_ylim(-0.14, 1.12)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('(a) 重排算子 $\\mathcal{A}=P^TAP$ 的分块与稀疏结构', loc='left', pad=6, color=INK, fontweight='bold')

    x0, x1, xs = 0.06, 0.94, 0.72
    y0, y1, ys = 0.06, 0.94, 0.28

    ax.add_patch(Rectangle((x0, ys), xs - x0, y1 - ys, fc=TINT_BLUE, ec='none', zorder=0))
    ax.add_patch(Rectangle((xs, ys), x1 - xs, y1 - ys, fc='white', ec='none', zorder=0))
    ax.add_patch(Rectangle((x0, y0), xs - x0, ys - y0, fc='white', ec='none', zorder=0))
    ax.add_patch(Rectangle((xs, y0), x1 - xs, ys - y0, fc=TINT_RED, ec='none', zorder=0))

    # C(delta) block-tridiagonal band
    band_c = 0.048
    ax.add_patch(Polygon([
        (x0, y1), (x0 + band_c, y1), (xs, ys + band_c),
        (xs, ys), (xs - band_c, ys), (x0, y1 - band_c)
    ], closed=True, fc=NAVY, alpha=0.18, ec='none', zorder=1))
    ax.plot([x0, xs], [y1, ys], color=NAVY, lw=0.75, alpha=0.55, zorder=1.5)

    # Localized compression channel on 3 shock cells
    xm = 0.5 * (x0 + xs)
    ym = 0.5 * (y1 + ys)
    ds = 0.045
    ax.add_patch(Rectangle((xm - ds, ym - ds), 2 * ds, 2 * ds,
                           fc=TEAL, alpha=0.45, ec=TEAL, lw=1.0, zorder=2.5))
    ax.annotate(r'$+\alpha_c B_c^{\mathrm{loc}}$' + '\n(激波层 3 格)',
                xy=(xm - ds, ym - 0.01), xytext=(x0 + 0.05, ys + 0.14),
                ha='left', va='center', fontsize=7.1, color=TEAL, fontweight='bold',
                arrowprops=dict(arrowstyle='-|>', color=TEAL, lw=0.9, mutation_scale=8))

    # S(q, delta) scalar tridiagonal band
    band_s = 0.028
    ax.add_patch(Polygon([
        (xs, ys), (xs + band_s, ys), (x1, y0 + band_s),
        (x1, y0), (x1 - band_s, y0), (xs, ys - band_s)
    ], closed=True, fc=BRICK, alpha=0.35, ec='none', zorder=1.5))
    ax.plot([xs, x1], [ys, y0], color=BRICK, lw=1.1, zorder=2)

    # E(delta) and F(delta) cell-wise diagonal coupling stripes
    ax.plot([xs, x1], [y1, ys], color=OCHRE, lw=3.0, alpha=0.30, solid_capstyle='butt', zorder=1.5)
    ax.plot([xs, x1], [y1, ys], color=OCHRE, lw=0.9, ls='--', zorder=2)
    ax.plot([x0, xs], [ys, y0], color=OCHRE, lw=3.0, alpha=0.30, solid_capstyle='butt', zorder=1.5)
    ax.plot([x0, xs], [ys, y0], color=OCHRE, lw=0.9, ls='--', zorder=2)

    # Partitions and crisp brackets
    ax.plot([xs, xs], [y0, y1], color=SLATE, lw=0.75, zorder=3)
    ax.plot([x0, x1], [ys, ys], color=SLATE, lw=0.75, zorder=3)
    bt = 0.025
    ax.plot([x0 + bt, x0 - 0.015, x0 - 0.015, x0 + bt], [y1 + 0.01, y1 + 0.01, y0 - 0.01, y0 - 0.01], color=INK, lw=1.35, zorder=4)
    ax.plot([x1 - bt, x1 + 0.015, x1 + 0.015, x1 - bt], [y1 + 0.01, y1 + 0.01, y0 - 0.01, y0 - 0.01], color=INK, lw=1.35, zorder=4)

    # Clean block labels with zero border collisions
    ax.text(x0 + 0.43, y1 - 0.14, '压缩块 $C(\\delta)$\n含主导奇偶模态 $\\lambda_\\star$\n（块三对角）',
            ha='center', va='center', fontsize=7.4, color=NAVY)
    ax.text(0.5 * (xs + x1), 0.5 * (ys + y1) + 0.14, '$E(\\delta)$\n$\\propto \\delta^p H_{cs}$',
            ha='center', va='center', fontsize=7.2, color=OCHRE,
            bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.90))
    ax.text(0.5 * (xs + x1) - 0.005, 0.5 * (ys + y1) - 0.16, '回传耦合\n($\\delta=0$ 为 $0$)',
            ha='center', va='center', fontsize=6.55, color=SLATE,
            bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.90))
    ax.text(0.39, 0.115, '外传耦合 $F(\\delta)\\propto\\delta^p H_{sc}$',
            ha='center', va='center', fontsize=6.9, color=OCHRE,
            bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.90))
    ax.text(0.57, 0.215, '($\\delta=0$ 为 $0$)',
            ha='center', va='center', fontsize=6.55, color=SLATE)
    ax.text(0.5 * (xs + x1), 0.5 * (y0 + ys) + 0.055, '$S_0+qB_s$',
            ha='center', va='center', fontsize=7.1, color=BRICK, fontweight='bold',
            bbox=dict(boxstyle='square,pad=0.06', fc=TINT_RED, ec='none', alpha=0.88))
    ax.text(0.5 * (xs + x1), y0 + 0.045, '三对角', ha='center', va='center', fontsize=6.6, color=BRICK)

    ax.text(x0 - 0.055, 0.5 * (ys + y1), '压缩\n$3N_x$\n($\\delta\\rho,\\delta\\rho u,\\delta E$)',
            ha='right', va='center', fontsize=6.8, color=NAVY)
    ax.text(x0 - 0.055, 0.5 * (y0 + ys), '剪切\n$N_x$\n($\\delta\\rho v$)',
            ha='right', va='center', fontsize=6.8, color=BRICK)
    ax.text(0.5 * (x0 + xs), y1 + 0.055, '$3N_x$', ha='center', va='bottom', fontsize=7.2, color=SLATE)
    ax.text(0.5 * (xs + x1), y1 + 0.055, '$N_x$', ha='center', va='bottom', fontsize=7.2, color=SLATE)
    ax.text(0.50, -0.06, '注：$qB_s$ 仅支撑于剪切三对角块；$\\alpha_c B_c^{\\mathrm{loc}}$ 直入压缩块激波层',
            ha='center', va='center', fontsize=6.9, color=SLATE)

    # ---- Panel (b): Minimalist TikZ-style perturbation-path diagram ----
    ax2 = axs[1]
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.axis('off')
    ax2.set_title('(b) 跨子空间两程回路（盲区）与同子空间对齐机理', loc='left', pad=6, color=INK, fontweight='bold')

    def tikz_node(ax_, cx, cy, w, h, text, ec=INK, fc='white', accent=None, fs=7.4):
        ax_.add_patch(Rectangle((cx - w/2, cy - h/2), w, h, fc=fc, ec=ec, lw=0.85, zorder=2))
        if accent is not None:
            ax_.add_patch(Rectangle((cx - w/2, cy - h/2), 0.011, h, fc=accent, ec='none', zorder=3))
        ax_.text(cx + (0.005 if accent else 0.0), cy, text, ha='center', va='center',
                 fontsize=fs, color=INK, linespacing=1.35, zorder=4)

    ax2.text(0.01, 0.94, '机制 I：通道错配（剪切通道 $qB_s$ 作用于压缩主导模态）',
             ha='left', va='center', fontsize=7.9, color=BRICK, fontweight='bold')

    tikz_node(ax2, 0.18, 0.72, 0.32, 0.21,
              '压缩目标模态\n$(\\lambda_\\star,\\, r_\\star,\\, \\ell_\\star)$\nNyquist 奇偶不稳定',
              ec=NAVY, fc=TINT_BLUE, accent=NAVY, fs=7.3)
    tikz_node(ax2, 0.78, 0.72, 0.40, 0.21,
              '剪切补空间调制\n$R(q)\\, B_s\\, R(q)$\n$R(q)=(\\lambda_\\star I-S_0-qB_s)^{-1}$',
              ec=BRICK, fc=TINT_RED, accent=BRICK, fs=7.2)

    arrow(ax2, (0.35, 0.775), (0.57, 0.775), color=OCHRE, lw=1.25, rad=-0.20, ms=9.5)
    ax2.text(0.46, 0.865, '外传 $F(\\delta)\\sim\\delta^p$\n（压力梯度）', ha='center', va='center', fontsize=6.9, color=OCHRE)
    arrow(ax2, (0.57, 0.665), (0.35, 0.665), color=OCHRE, lw=1.25, rad=-0.20, ms=9.5)
    ax2.text(0.46, 0.575, '回传 $E(\\delta)\\sim\\delta^p$\n（横向对流）', ha='center', va='center', fontsize=6.9, color=OCHRE)

    ax2.text(0.50, 0.465,
             r'两程耦合乘积：$\partial_q\lambda(\pi-\delta) = \delta^{2p}\chi_{2p}(q) + O(\delta^{2p+2})$，在 $\delta=0$ 精确断路',
             ha='center', va='center', fontsize=7.35, color=BRICK)

    ax2.plot([0.01, 0.99], [0.395, 0.395], color=MUTED, lw=0.7, ls='--')

    ax2.text(0.01, 0.335, '机制 II：通道对齐（激波局部压缩通道 $\\alpha_c B_c^{\\mathrm{loc}}$ 直入压缩块）',
             ha='left', va='center', fontsize=7.9, color=TEAL, fontweight='bold')

    tikz_node(ax2, 0.185, 0.155, 0.34, 0.19,
              '激波局部压缩通道\n$\\alpha_c B_{c,\\star}^{\\mathrm{loc}}$（4.7%–8.6% 格）',
              ec=TEAL, fc=TINT_TEAL, accent=TEAL, fs=7.2)
    tikz_node(ax2, 0.725, 0.155, 0.52, 0.19,
              '压缩模态直接投影（无跨子空间衰减）\n$s_c^{\\mathrm{loc}}(\\pi) = (\\ell_\\star^* B_{c,\\star}^{\\mathrm{loc}} r_\\star)/(\\ell_\\star^* r_\\star) = O(1) < 0$',
              ec=NAVY, fc='white', accent=TEAL, fs=6.95)
    arrow(ax2, (0.365, 0.155), (0.455, 0.155), color=TEAL, lw=1.35, ms=9.5)
    ax2.text(0.41, 0.20, '直通', ha='center', va='bottom', fontsize=6.9, color=TEAL)

    save_fig(fig, 'fig2_subspace_coupling')


def fig_s3_resolvent_reduction():
    """Fig. 3: Visual matrix-reduction schematic (left) + quantitative linear-solve budget scaling (right)."""
    fig, axs = plt.subplots(
        1, 2, figsize=(9.0, 3.75),
        gridspec_kw={'width_ratios': [1.20, 0.90], 'wspace': 0.28}
    )

    # ---- Panel (a): Clean matrix-dimension reduction & outer-product broadcast schematic ----
    ax = axs[0]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis('off')
    ax.set_title('(a) 预解式降维与跨参数/跨波数复用机制', loc='left', pad=6, color=INK, fontweight='bold')

    def draw_mini_matrix(ax_, x, y, s, mode='coupled', col=NAVY, label=''):
        ax_.add_patch(Rectangle((x, y), s, s, fc='white', ec=INK, lw=0.8, zorder=3))
        if mode == 'coupled':
            b = s * 0.14
            ax_.add_patch(Polygon([(x, y+s), (x+b, y+s), (x+s, y+b), (x+s, y), (x+s-b, y), (x, y+s-b)],
                                  fc=col, alpha=0.28, ec='none', zorder=3.5))
            ax_.plot([x, x+s], [y+s, y], color=col, lw=0.8, zorder=4)
            ax_.plot([x+0.75*s, x+0.75*s], [y, y+s], color=MUTED, lw=0.45, ls=':', zorder=4)
            ax_.plot([x, x+s], [y+0.25*s, y+0.25*s], color=MUTED, lw=0.45, ls=':', zorder=4)
        elif mode == 'comp':
            b = s * 0.15
            ax_.add_patch(Polygon([(x, y+s), (x+b, y+s), (x+s, y+b), (x+s, y), (x+s-b, y), (x, y+s-b)],
                                  fc=col, alpha=0.25, ec='none', zorder=3.5))
            ax_.plot([x, x+s], [y+s, y], color=col, lw=0.8, zorder=4)
        elif mode == 'tridiag':
            b = s * 0.11
            ax_.add_patch(Polygon([(x, y+s), (x+b, y+s), (x+s, y+b), (x+s, y), (x+s-b, y), (x, y+s-b)],
                                  fc=col, alpha=0.38, ec='none', zorder=3.5))
            ax_.plot([x, x+s], [y+s, y], color=col, lw=0.95, zorder=4)
        if label:
            ax_.text(x + s/2, y - 0.032, label, ha='center', va='top', fontsize=6.7, color=INK)

    # Top strip: Traditional direct sweep
    ax.text(0.01, 0.94, '传统直接谱扫掠：每个 $(q_k, \\delta_j)$ 重复求解 $4N_x$ 维耦合矩阵',
            ha='left', va='center', fontsize=7.4, color=BRICK, fontweight='bold')
    for idx in range(2, -1, -1):
        ox = 0.04 + idx * 0.020
        oy = 0.70 + idx * 0.016
        draw_mini_matrix(ax, ox, oy, 0.138, mode='coupled', col=BRICK)
    ax.text(0.13, 0.665, '$n_q\\times n_\\delta$ 个 $4N_x$ 维矩阵', ha='center', va='top', fontsize=6.7, color=SLATE)
    arrow(ax, (0.245, 0.785), (0.325, 0.785), color=BRICK, lw=1.1, ms=8.5)
    ax.add_patch(Rectangle((0.34, 0.695), 0.64, 0.18, fc=TINT_RED, ec=BRICK, lw=0.75, zorder=2))
    ax.text(0.66, 0.785,
            '重复执行 $n_q n_\\delta$ 次 $4N_x$ 维 LU 与逆迭代特征求解\n'
            '微弱位移 $|\\Delta\\lambda|\\ll|\\lambda|$ 易受抵消，难以跨波数复用',
            ha='center', va='center', fontsize=6.9, color=INK, linespacing=1.42)

    # Divider with resolvent identity
    ax.plot([0.01, 0.98], [0.58, 0.58], color=MUTED, lw=0.65, ls='--')
    ax.text(0.50, 0.58,
            '  预解式恒等式：$R(q)-R(q_0)=(q-q_0)R(q)B_s R(q_0)$  ',
            ha='center', va='center', fontsize=7.3, color=NAVY, fontweight='bold',
            bbox=dict(boxstyle='square,pad=0.14', fc='white', ec='none'))

    # Bottom section: 3-stage reduction (clean concise header, zero right-edge touch)
    ax.text(0.01, 0.495, '本文免求积降维：一次初始化 + $O(N_x)$ 三对角求解 + 零成本复用',
            ha='left', va='center', fontsize=7.35, color=NAVY, fontweight='bold')

    # Stage 1
    draw_mini_matrix(ax, 0.03, 0.275, 0.115, mode='comp', col=NAVY, label='$C_\\star$ ($3N_x$)')
    draw_mini_matrix(ax, 0.185, 0.305, 0.072, mode='tridiag', col=NAVY, label='$M(q_0)$')
    ax.text(0.145, 0.43, '共享初始化（仅 1 次）', ha='center', va='center', fontsize=6.95, color=NAVY, fontweight='bold')
    ax.text(0.145, 0.105, '求 $(\\lambda_\\star,\\ell_\\star,r_\\star)$\n缓存 $h_0=B_s z_0$', ha='center', va='center', fontsize=6.7, color=SLATE)

    arrow(ax, (0.28, 0.34), (0.355, 0.34), color=NAVY, lw=1.1, ms=8.5)

    # Stage 2
    draw_mini_matrix(ax, 0.405, 0.305, 0.072, mode='tridiag', col=TEAL, label='$M(q_k)$ ($N_x$)')
    ax.text(0.44, 0.43, '逐候选 $O(N_x)$ 求解', ha='center', va='center', fontsize=6.95, color=TEAL, fontweight='bold')
    ax.text(0.44, 0.105, '三对角 $M(q_k)y_k=h_0$\n得 $K_{\\mathrm{base}}(q_k;q_0)$', ha='center', va='center', fontsize=6.7, color=SLATE)

    arrow(ax, (0.505, 0.34), (0.59, 0.34), color=TEAL, lw=1.1, ms=8.5)

    # Stage 3: Outer-product grid
    gx0, gy0, gw, gh = 0.62, 0.25, 0.34, 0.145
    ax.add_patch(Rectangle((gx0, gy0), gw, gh, fc=TINT_OCHRE, ec=OCHRE, lw=0.8, zorder=2))
    for k in range(1, 4):
        ax.plot([gx0 + k*gw/4, gx0 + k*gw/4], [gy0, gy0+gh], color=OCHRE, lw=0.45, alpha=0.6, zorder=3)
    for r in range(1, 3):
        ax.plot([gx0, gx0+gw], [gy0 + r*gh/3, gy0 + r*gh/3], color=OCHRE, lw=0.45, alpha=0.6, zorder=3)
    ax.text(gx0 + gw/2, 0.43, '零成本跨模态/跨模板广播', ha='center', va='center', fontsize=6.95, color=OCHRE, fontweight='bold')
    ax.text(gx0 + gw/2, gy0 - 0.032, r'标量乘 $c_p^2\delta_j^{2p}K_{\mathrm{base}}(q_k;q_0)$',
            ha='center', va='top', fontsize=6.85, color=INK)
    ax.text(gx0 + gw/2, 0.085, '覆盖任意近端点 $\\delta_j$ 与表 2.2 模板\n（零额外线性求解）',
            ha='center', va='center', fontsize=6.6, color=SLATE)

    # ---- Panel (b): Exact linear-solve budget comparison vs n_q (3 modes) ----
    ax2 = axs[1]
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    nq = np.arange(1, 33)
    n_modes = 3
    c_gauss = 16 * nq
    c_direct = n_modes * nq
    c_res = 1 + nq

    ax2.semilogy(nq, c_gauss, color=OCHRE, ls='-.', lw=1.4, label=r'8 点 Gauss 求积（$16 n_q$ 次 $N_x$ 三对角）')
    ax2.semilogy(nq, c_direct, color=BRICK, ls='--', lw=1.4, label=r'直接谱扫掠（$3 n_q$ 次完整 $4N_x$ 特征解）')
    ax2.semilogy(nq, c_res, color=NAVY, ls='-', lw=1.7, label=r'本文预解式（$1+n_q$ 次 $N_x$ 三对角）')

    # Clean non-crossing annotations in open pockets
    ax2.annotate('', xy=(22, 23), xytext=(22, 352),
                 arrowprops=dict(arrowstyle='<->', color=SLATE, lw=0.85, mutation_scale=8))
    ax2.text(23.0, 165, '减至 $1/16$\n且无求积误差', ha='left', va='center', fontsize=6.75, color=OCHRE)

    ax2.annotate('单次代价低：$O(N_x)$ vs $4N_x$ LU\n$N_x=512$ 三模态实测提速 $75.9\\times$',
                 xy=(14, 15), xytext=(4.2, 2.3),
                 ha='left', va='center', fontsize=6.75, color=NAVY,
                 arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=0.85, mutation_scale=8))

    ax2.set_xlim(1, 33)
    ax2.set_ylim(1.2, 2600)
    ax2.set_xlabel(r'候选参数数量 $n_q$（以 3 个近端点波数为例）')
    ax2.set_ylabel('线性系统 / 特征求解次数')
    ax2.set_title('(b) 批量查询求解次数与维度缩减对比', loc='left', pad=6, color=INK, fontweight='bold')
    ax2.grid(True, which='major', color=GRID_C, lw=0.5, alpha=0.7)
    ax2.legend(loc='upper left', frameon=False, fontsize=6.6, handlelength=1.9, labelspacing=0.3)

    save_fig(fig, 'fig3_resolvent_reduction')


def fig_s4_workflow_guard():
    """Fig. 4: Complex-plane geometry of real-part projection / sign flip (left) +
    clean orthogonal 3-tier verification ladder (right)."""
    fig, axs = plt.subplots(
        1, 2, figsize=(9.0, 3.85),
        gridspec_kw={'width_ratios': [1.02, 1.08], 'wspace': 0.22}
    )

    # ---- Panel (a): Complex-plane geometry of real-part projection & sign-flip risk ----
    ax = axs[0]
    ax.set_xlim(-1.12, 1.44)
    ax.set_ylim(-1.26, 0.90)
    ax.set_aspect('equal')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_position(('data', 0.0))
    ax.spines['bottom'].set_position(('data', 0.0))
    ax.spines['left'].set_color(INK)
    ax.spines['bottom'].set_color(INK)
    ax.spines['left'].set_linewidth(0.85)
    ax.spines['bottom'].set_linewidth(0.85)
    ax.set_xticks([])
    ax.set_yticks([])

    ax.axvline(0.0, color=BRICK, ls='--', lw=1.0, alpha=0.55, zorder=1)
    ax.text(1.38, 0.05, r'$\mathrm{Re}\,Z$', ha='right', va='bottom', fontsize=8.0, color=INK)
    ax.text(0.05, 0.85, r'$\mathrm{Im}\,Z$', ha='left', va='top', fontsize=8.0, color=INK)
    ax.text(-0.06, 0.72, '稳定/失稳\n符号分界线\n($\\mathrm{Re}=0$)', ha='right', va='top', fontsize=6.7, color=BRICK)

    # Case A: Strong real-part projection
    pz_a = (0.90, 0.14)
    rad_a = 0.16
    arrow(ax, (0.0, 0.0), pz_a, color=NAVY, lw=1.35, ms=9.5, zorder=4)
    ax.add_patch(Circle(pz_a, rad_a, fc=NAVY, alpha=0.14, ec=NAVY, lw=0.95, zorder=2))
    ax.scatter([pz_a[0]], [pz_a[1]], color=NAVY, s=18, zorder=5)
    ax.scatter([pz_a[0] - 0.05], [pz_a[1] + 0.06], color=INK, marker='D', s=15, zorder=6)
    ax.text(0.84, 0.44, '情形 A：强实部投影\n（主通量 / Roe，$\\rho_R\\approx 1$）\n误差圆远离虚轴 $\\Rightarrow I_R\\leq 0.05$',
            ha='center', va='bottom', fontsize=6.8, color=NAVY)
    ax.plot([pz_a[0], pz_a[0] + rad_a], [pz_a[1], pz_a[1]], color=NAVY, lw=0.7, ls=':')
    ax.text(pz_a[0] + 0.02, pz_a[1] - 0.24, r'误差半径 $E_{\mathrm{emp}}$', ha='center', va='top', fontsize=6.6, color=NAVY)

    # Case B: Weak real-part projection
    pz_b = (0.09, -0.84)
    rad_b = 0.20
    arrow(ax, (0.0, 0.0), pz_b, color=BRICK, lw=1.35, ms=9.5, zorder=4)
    ax.add_patch(Circle(pz_b, rad_b, fc=BRICK, alpha=0.15, ec=BRICK, lw=0.95, zorder=2))
    ax.scatter([pz_b[0]], [pz_b[1]], color=BRICK, s=18, zorder=5)
    z_true_b = (-0.08, -0.88)
    ax.scatter([z_true_b[0]], [z_true_b[1]], color=INK, marker='D', s=19, zorder=6)
    ax.annotate('$Z_{\\mathrm{dir}}$\n(实际反号)', xy=z_true_b, xytext=(-0.62, -0.80),
                ha='center', va='center', fontsize=6.8, color=INK,
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, mutation_scale=7.5))
    ax.annotate('$P_Z$（端点预测）', xy=pz_b, xytext=(0.45, -0.52),
                ha='left', va='center', fontsize=6.8, color=BRICK,
                arrowprops=dict(arrowstyle='-|>', color=BRICK, lw=0.8, mutation_scale=7.5))
    ax.text(0.84, -0.99, '情形 B：弱实部投影\n（Rusanov $M=10$, $\\rho_R\\approx 1.1\\%$）\n误差圆跨越虚轴 $\\Rightarrow$ 触发核查',
            ha='center', va='center', fontsize=6.8, color=BRICK)

    ax.set_title('(a) 复响应误差与实部符号误判的复平面几何机理', loc='left', pad=8, color=INK, fontweight='bold')

    # ---- Panel (b): Strictly orthogonal 3-tier verification ladder ----
    ax2 = axs[1]
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.axis('off')
    ax2.set_title('(b) 分层可靠性筛查与自适应核查架构', loc='left', pad=8, color=INK, fontweight='bold')

    def tier_card(ax_, y_bot, h, title, body, accent, bg, out_text, out_col):
        x_l, w = 0.02, 0.67
        ax_.add_patch(Rectangle((x_l, y_bot), w, h, fc=bg, ec=SLATE, lw=0.8, zorder=2))
        ax_.add_patch(Rectangle((x_l, y_bot), 0.015, h, fc=accent, ec='none', zorder=3))
        ax_.text(x_l + 0.032, y_bot + h - 0.042, title, ha='left', va='top',
                 fontsize=7.5, color=accent, fontweight='bold', zorder=4)
        ax_.text(x_l + 0.032, y_bot + h - 0.112, body, ha='left', va='top',
                 fontsize=6.9, color=INK, linespacing=1.35, zorder=4)
        ym = y_bot + h / 2
        arrow(ax_, (x_l + w + 0.005, ym), (0.785, ym), color=out_col, lw=1.05, ms=8.5)
        ax_.add_patch(Rectangle((0.795, ym - 0.055), 0.19, 0.11, fc='white', ec=out_col, lw=0.85, zorder=2))
        ax_.text(0.89, ym, out_text, ha='center', va='center', fontsize=6.95, color=out_col, fontweight='bold', zorder=4)

    tier_card(
        ax2, 0.72, 0.24,
        '层级 1 · 端点免求积预览（$O(N_x)$）',
        '五项筛查 ($\\eta_B, d_c/\\|C_\\star\\|_\\infty, \\kappa_\\star, r_s, \\rho_{\\mathrm{alg}}$)\n'
        '计算 $P_Z=\\delta^{2p}c_Z(q)$ 与实部裕量 $I_R$',
        NAVY, TINT_BLUE, '直接采信\n($I_R\\leq 0.05$)', TEAL
    )
    arrow(ax2, (0.355, 0.715), (0.355, 0.615), color=OCHRE, lw=1.15, ms=9)
    ax2.text(0.375, 0.665, '筛查未通过 / 弱实部投影 $I_R>0.05$ / 落入临界带',
             ha='left', va='center', fontsize=6.55, color=OCHRE)

    tier_card(
        ax2, 0.37, 0.24,
        '层级 2 · 防消减双算法核查（双精度 $4N_x$）',
        '移位逆迭代 + ARPACK 双算法交叉验证\n'
        '由交叉内积式 (2.27) 得 $D_1,D_2$ 与分辨带 $E_{\\mathrm{dir}}$',
        OCHRE, TINT_OCHRE, '双精度确认\n(远离 $E_{\\mathrm{dir}}$)', NAVY
    )
    arrow(ax2, (0.355, 0.365), (0.355, 0.265), color=BRICK, lw=1.15, ms=9)
    ax2.text(0.375, 0.315, '预算阈值落入双精度分辨带 $E_{\\mathrm{dir}}$',
             ha='left', va='center', fontsize=6.55, color=BRICK)

    tier_card(
        ax2, 0.02, 0.24,
        '层级 3 · 多精度自适应裁决（50 / 80 位）',
        '独立标量通量高精度求解得 $D_{50}, D_{80}$\n'
        '由多精度分辨带 $E_{\\mathrm{mp}}$ 锁定临界结论',
        BRICK, TINT_RED, '高精度\n最终裁决', BRICK
    )

    save_fig(fig, 'fig4_workflow_guard')


def main():
    fig_s1_domain_and_symbols()
    fig_s2_subspace_coupling()
    fig_s3_resolvent_reduction()
    fig_s4_workflow_guard()
    print('All 4 redesigned JCP-grade principle figures generated successfully.')


if __name__ == '__main__':
    main()
