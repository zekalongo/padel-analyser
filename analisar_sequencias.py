#!/usr/bin/env python3
"""
Analisador de Sequencias de Impactos — FORA vs DENTRO

Em vez de classificar impactos isolados, agrupa impactos proximos em
sequencias (= um arremesso) e determina qual superficie foi atingida primeiro.

Regra do padel:
  FORA   = vidro ANTES do chao  (ponto perdido)
  DENTRO = chao ANTES do vidro  (bola ainda em jogo)

Uso basico:
    python analisar_sequencias.py

Uso avancado:
    python analisar_sequencias.py <audio.mp4> --gap 1.5 --tapete t1.mp4 t2.mp4 --vidro v1.mp4 v2.mp4
"""

import sys
import os
import warnings
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analisar_impactos import (
    carregar_audio, detectar_impactos, extrair_janela, calcular_metricas
)
from classificar_impactos import (
    construir_perfil, classificar_impacto,
    COR_TAPETE, COR_VIDRO,
    DEFAULT_TAPETE, DEFAULT_VIDRO
)

# ─── Visual ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#1a1a2e',
    'axes.facecolor':   '#16213e',
    'axes.edgecolor':   '#444',
    'axes.labelcolor':  '#ccc',
    'xtick.color':      '#aaa',
    'ytick.color':      '#aaa',
    'text.color':       '#eee',
    'grid.color':       '#333',
    'grid.linestyle':   '--',
    'grid.alpha':       0.5,
    'figure.dpi':       150,
})

COR_FORA         = '#ef5350'   # vermelho
COR_DENTRO       = '#66bb6a'   # verde
COR_INCONCLUSIVO = '#ffa726'   # laranja


def cor_veredicto(v):
    if 'FORA'   in v: return COR_FORA
    if 'DENTRO' in v: return COR_DENTRO
    return COR_INCONCLUSIVO


# ─── Agrupamento em sequencias ────────────────────────────────────────────────
def agrupar_sequencias(metricas_lista, max_gap_s=1.5):
    """
    Agrupa impactos consecutivos com gap <= max_gap_s entre si.
    Cada grupo = uma sequencia (= um arremesso ou troca de superficie).
    """
    if not metricas_lista:
        return []

    sequencias  = []
    grupo_atual = [metricas_lista[0]]

    for m in metricas_lista[1:]:
        gap = m['time'] - grupo_atual[-1]['time']
        if gap <= max_gap_s:
            grupo_atual.append(m)
        else:
            sequencias.append(grupo_atual)
            grupo_atual = [m]

    sequencias.append(grupo_atual)
    return sequencias


# ─── Veredicto por sequencia ──────────────────────────────────────────────────
def analisar_sequencia(seq, p_tapete, p_vidro, min_gap_inconclusivo=0.05):
    """
    Classifica cada impacto e determina o veredicto da sequencia.

    Logica:
    - 1 impacto: classifica e retorna com '?' (sem confirmacao de par)
    - 2+ impactos: veredicto = classe do PRIMEIRO impacto
      - Bonus de confianca se o segundo confirma a sequencia oposta
      - Penalidade se o gap entre 1o e 2o e muito curto (< 150ms)
      - INCONCLUSIVO se gap < 50ms ou confianca final < 15%
    """
    # Classifica cada impacto individualmente
    classificados = []
    for m in seq:
        classe, conf, dt, dv = classificar_impacto(m, p_tapete, p_vidro)
        classificados.append({**m, 'classe': classe, 'confianca': conf,
                               'dist_tapete': dt, 'dist_vidro': dv})

    primeiro = classificados[0]

    # Sequencia de 1 impacto apenas
    if len(classificados) == 1:
        ver  = 'FORA?' if primeiro['classe'] == 'VIDRO' else 'DENTRO?'
        conf = primeiro['confianca'] * 0.6   # menos certeza sem par
        return ver, conf, classificados

    segundo = classificados[1]
    gap     = segundo['time'] - primeiro['time']

    # Gap microscopico = impossiveldiferenciar
    if gap < min_gap_inconclusivo:
        return 'INCONCLUSIVO', 0.0, classificados

    # Veredicto baseado em quem chegou primeiro
    if primeiro['classe'] == 'VIDRO':
        veredicto = 'FORA'
        bonus = 0.15 if segundo['classe'] == 'TAPETE' else 0.0
    else:
        veredicto = 'DENTRO'
        bonus = 0.15 if segundo['classe'] == 'VIDRO' else 0.0

    conf = min(1.0, primeiro['confianca'] + bonus)

    # Penaliza gap curto (os sons se misturam no ambiente)
    if gap < 0.15:
        conf *= 0.50
    elif gap < 0.30:
        conf *= 0.75

    if conf < 0.15:
        veredicto = 'INCONCLUSIVO'

    return veredicto, float(conf), classificados


# ─── Grafico ─────────────────────────────────────────────────────────────────
def plotar(y, sr, resultados, pasta_saida, nome_arquivo):
    n = len(resultados)
    if n == 0:
        print("     Nenhuma sequencia para plotar.")
        return

    # Layout: waveform no topo + 1 faixa por sequencia
    alturas = [3.5] + [1.0] * n
    fig, axes = plt.subplots(n + 1, 1, figsize=(16, 4 + n * 1.2),
                              gridspec_kw={'height_ratios': alturas})
    if n == 0:
        axes = [axes]

    fig.suptitle(f'Analise de Sequencias — {nome_arquivo}',
                 fontsize=13, fontweight='bold', color='white', y=0.99)

    duracao = len(y) / sr
    t_full  = np.linspace(0, duracao, len(y))
    amp_max = max(np.max(np.abs(y)), 1e-6)

    # ── Waveform completo ─────────────────────────────────────────────────────
    ax0 = axes[0]
    ax0.plot(t_full, y, color='#546e7a', linewidth=0.3, alpha=0.8)
    ax0.axhline(0, color='#333', linewidth=0.5)

    for i, (ver, conf, imp_lista) in enumerate(resultados):
        cor  = cor_veredicto(ver)
        t_s  = max(0, imp_lista[0]['time'] - 0.12)
        t_e  = min(duracao, imp_lista[-1]['time'] + 0.28)

        ax0.axvspan(t_s, t_e, alpha=0.15, color=cor, zorder=1)

        for imp in imp_lista:
            c_imp = COR_VIDRO if imp['classe'] == 'VIDRO' else COR_TAPETE
            ax0.axvline(imp['time'], color=c_imp, linewidth=1.8, alpha=0.85, zorder=2)

        t_label = (imp_lista[0]['time'] + imp_lista[-1]['time']) / 2
        conf_s  = f'\n{conf*100:.0f}%' if 'INCON' not in ver else ''
        ax0.text(t_label, amp_max * 0.78, f'S{i+1}\n{ver}{conf_s}',
                 ha='center', va='top', fontsize=7.5, color=cor,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='#0d1117', alpha=0.75))

    ax0.set_xlim([0, duracao])
    ax0.set_ylabel('Amplitude', fontsize=9)
    ax0.set_title('Forma de Onda com Sequencias Identificadas', color='#bbb', fontsize=10)
    ax0.grid(True)

    # Legenda
    leg = [
        mpatches.Patch(color=COR_FORA,         label='FORA  (vidro primeiro)'),
        mpatches.Patch(color=COR_DENTRO,        label='DENTRO (chao primeiro)'),
        mpatches.Patch(color=COR_INCONCLUSIVO,  label='INCONCLUSIVO'),
        mpatches.Patch(color=COR_VIDRO,         label='Impacto no Vidro'),
        mpatches.Patch(color=COR_TAPETE,        label='Impacto no Tapete/Chao'),
    ]
    ax0.legend(handles=leg, fontsize=7.5, framealpha=0.3, loc='upper right', ncol=2)

    # ── Faixas de detalhe por sequencia ──────────────────────────────────────
    for i, (ver, conf, imp_lista) in enumerate(resultados):
        ax  = axes[i + 1]
        cor = cor_veredicto(ver)
        ax.set_facecolor('#0d1117')
        ax.set_yticks([])
        ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(cor)
            sp.set_linewidth(1.5)

        # Monta descricao textual da sequencia
        desc_partes = []
        for j, imp in enumerate(imp_lista):
            c_imp = COR_VIDRO if imp['classe'] == 'VIDRO' else COR_TAPETE
            desc_partes.append((imp, c_imp))

        x = 0.01
        ax.text(x, 0.5, f'  S{i+1}  ', fontsize=9, color=cor,
                fontweight='bold', va='center', transform=ax.transAxes)
        x += 0.055

        for j, (imp, c_imp) in enumerate(desc_partes):
            txt = f"t={imp['time']:.2f}s  {imp['classe']} ({imp['confianca']*100:.0f}%)"
            ax.text(x, 0.5, txt, fontsize=8.5, color=c_imp,
                    va='center', transform=ax.transAxes)
            x += 0.19
            if j < len(desc_partes) - 1:
                prox_t = desc_partes[j + 1][0]['time']
                gap_s  = prox_t - imp['time']
                ax.text(x, 0.5, f'  +{gap_s:.2f}s  ', fontsize=8,
                        color='#888', va='center', transform=ax.transAxes)
                x += 0.07

        conf_s = f'{conf*100:.0f}%' if 'INCON' not in ver else '---'
        ax.text(0.78, 0.5, f'VEREDICTO:  {ver}   {conf_s}',
                fontsize=10, color=cor, fontweight='bold',
                va='center', ha='left', transform=ax.transAxes)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(pasta_saida, exist_ok=True)
    caminho = os.path.join(pasta_saida, 'sequencias.png')
    plt.savefig(caminho, bbox_inches='tight')
    plt.close(fig)
    print(f"[>>] Grafico salvo: {caminho}")


# ─── Tabela terminal ──────────────────────────────────────────────────────────
def imprimir_tabela(resultados):
    print()
    print("=" * 68)
    print("  RESULTADO POR SEQUENCIA (ARREMESSO)")
    print("=" * 68)

    for i, (ver, conf, imp_lista) in enumerate(resultados):
        t_ini   = imp_lista[0]['time']
        t_fim   = imp_lista[-1]['time']
        conf_s  = f'{conf*100:.0f}%' if 'INCON' not in ver else '---'

        print(f"\n  Sequencia {i+1}  |  {t_ini:.2f}s - {t_fim:.2f}s  "
              f"|  {len(imp_lista)} impacto(s)")

        for j, imp in enumerate(imp_lista):
            gap_s = ''
            seta  = ''
            if j < len(imp_lista) - 1:
                gap_s = f'  (+{imp_lista[j+1]["time"] - imp["time"]:.2f}s depois)'
                seta  = ' ->'
            print(f"    [{j+1}] {imp['time']:.3f}s  {imp['classe']:6s}  "
                  f"conf={imp['confianca']*100:.0f}%{gap_s}{seta}")

        print(f"  --> VEREDICTO: {ver:<15}  confianca: {conf_s}")

    print()
    print("=" * 68)
    foras   = sum(1 for v, _, __ in resultados if 'FORA'   in v)
    dentros = sum(1 for v, _, __ in resultados if 'DENTRO' in v)
    inconc  = sum(1 for v, _, __ in resultados if 'INCON'  in v)
    print(f"  FORA: {foras}  |  DENTRO: {dentros}  |  INCONCLUSIVO: {inconc}")
    print("=" * 68)
    print()


# ─── Arquivos default ─────────────────────────────────────────────────────────
_PASTA            = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'audios')
DEFAULT_MISTURADO = os.path.join(_PASTA, 'Tapete e Vidro misturado.mp4')


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('audio', nargs='?', default=DEFAULT_MISTURADO,
                        help='Audio a analisar (default: Tapete e Vidro misturado.mp4)')
    parser.add_argument('--tapete', nargs='+', default=DEFAULT_TAPETE)
    parser.add_argument('--vidro',  nargs='+', default=DEFAULT_VIDRO)
    parser.add_argument('--gap', type=float, default=1.5,
                        help='Gap max (segundos) entre impactos da mesma sequencia (default: 1.5)')
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        print(f"[ERRO] Arquivo nao encontrado: {args.audio}")
        sys.exit(1)

    print()
    print("=" * 60)
    print("  Analisador de Sequencias — FORA vs DENTRO")
    print("=" * 60)

    # Perfis de referencia
    p_tapete = construir_perfil(args.tapete, 'tapete')
    p_vidro  = construir_perfil(args.vidro,  'vidro')

    # Extrai impactos do audio alvo
    print(f"\n[>>] Processando: {os.path.basename(args.audio)}")
    y, sr = carregar_audio(args.audio)
    impactos_raw = detectar_impactos(y, sr, limiar_db=-20.0, distancia_min_ms=100.0)
    print(f"     {len(impactos_raw)} impacto(s) detectado(s)")

    metricas_lista = []
    for imp in impactos_raw:
        janela = extrair_janela(y, sr, imp['sample'])
        m      = calcular_metricas(janela, sr)
        m['time'] = imp['time']
        metricas_lista.append(m)

    # Agrupa em sequencias
    print(f"\n[>>] Agrupando sequencias (gap max = {args.gap}s)...")
    sequencias = agrupar_sequencias(metricas_lista, max_gap_s=args.gap)
    print(f"     {len(sequencias)} sequencia(s) identificada(s)")

    # Veredicto por sequencia
    resultados = []
    for seq in sequencias:
        ver, conf, imp_class = analisar_sequencia(seq, p_tapete, p_vidro)
        resultados.append((ver, conf, imp_class))

    # Saida
    imprimir_tabela(resultados)

    nome_base   = os.path.splitext(os.path.basename(args.audio))[0]
    pasta_saida = f"sequencias_{nome_base}"
    plotar(y, sr, resultados, pasta_saida, os.path.basename(args.audio))

    print(f"[OK] Concluido! Resultados em: {pasta_saida}/\n")


if __name__ == '__main__':
    main()
