#!/usr/bin/env python3
"""
Classificador de Impactos — Tapete vs Vidro
Aprende com gravacoes de referencia e classifica cada impacto de um audio misturado.

Uso basico (usa os arquivos padrao da pasta audios/):
    python classificar_impactos.py

Uso avancado:
    python classificar_impactos.py <misturado.mp4> --tapete t1.mp4 t2.mp4 --vidro v1.mp4 v2.mp4
"""

import sys
import os
import warnings
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# Importa funcoes do script de analise existente
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analisar_impactos import (
    carregar_audio, detectar_impactos, extrair_janela, calcular_metricas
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

COR_TAPETE = '#66bb6a'   # verde
COR_VIDRO  = '#4fc3f7'   # azul

# Features usadas na classificacao e seus pesos
# ZCR tem peso maior pois mostrou ser o melhor discriminador nos dados
FEATURES = ['centroide_hz', 'rolloff_hz', 'zcr']
PESOS    = {'centroide_hz': 1.0, 'rolloff_hz': 1.5, 'zcr': 3.0}


# ─── Extracao de metricas ─────────────────────────────────────────────────────
def extrair_metricas_arquivo(caminho, limiar_db=-20.0, dist_min_ms=100.0):
    y, sr = carregar_audio(caminho)
    impactos = detectar_impactos(y, sr, limiar_db=limiar_db, distancia_min_ms=dist_min_ms)
    resultado = []
    for imp in impactos:
        janela = extrair_janela(y, sr, imp['sample'])
        m = calcular_metricas(janela, sr)
        m['time'] = imp['time']
        resultado.append(m)
    return resultado


# ─── Perfil de referencia ─────────────────────────────────────────────────────
def construir_perfil(arquivos, nome_classe):
    print(f"\n[>>] Perfil de referencia: {nome_classe.upper()}")
    todos = []
    for arq in arquivos:
        if not os.path.isfile(arq):
            print(f"     [AVISO] Arquivo nao encontrado: {arq}")
            continue
        ms = extrair_metricas_arquivo(arq)
        print(f"     {os.path.basename(arq):45s} -> {len(ms)} impacto(s)")
        todos.extend(ms)

    if not todos:
        raise ValueError(f"Nenhum impacto valido encontrado para {nome_classe}")

    # Filtra os 10% com ZCR mais alto para remover ruido ambiental da referencia
    zcrs = np.array([m['zcr'] for m in todos])
    limite_zcr = np.percentile(zcrs, 90)
    todos_orig = len(todos)
    todos = [m for m in todos if m['zcr'] <= limite_zcr]
    removidos = todos_orig - len(todos)
    if removidos > 0:
        print(f"     Filtro anti-ruido: {removidos} impacto(s) ignorado(s) "
              f"(ZCR muito alto = provavelmente nao era bolinha)")

    perfil = {'_nome': nome_classe, '_n': len(todos), '_todos': todos}
    for f in FEATURES:
        vals = np.array([m[f] for m in todos])
        perfil[f] = {
            'media': float(np.median(vals)),   # mediana e mais robusta que media
            'std':   float(np.std(vals)) + 1e-6,
            'todos': vals.tolist(),
        }

    print(f"     [{len(todos)} impactos validos] "
          f"Centroide: {perfil['centroide_hz']['media']:.0f} Hz  |  "
          f"Rolloff: {perfil['rolloff_hz']['media']:.0f} Hz  |  "
          f"ZCR: {perfil['zcr']['media']:.4f}")
    return perfil


# ─── Classificacao ────────────────────────────────────────────────────────────
def classificar_impacto(m, p_tapete, p_vidro):
    """
    Calcula a distancia normalizada do impacto a cada centro de classe.
    A confianca e o quanto mais longe esta da classe perdedora vs ganhadora.
    """
    dt, dv = 0.0, 0.0
    for f in FEATURES:
        peso   = PESOS.get(f, 1.0)
        escala = (p_tapete[f]['std'] + p_vidro[f]['std']) / 2 + 1e-9
        dt += ((m[f] - p_tapete[f]['media']) / escala) ** 2 * peso
        dv += ((m[f] - p_vidro[f]['media'])  / escala) ** 2 * peso

    dt, dv = np.sqrt(dt), np.sqrt(dv)
    total  = dt + dv + 1e-9

    if dt <= dv:
        return 'TAPETE', float((dv - dt) / total), float(dt), float(dv)
    else:
        return 'VIDRO',  float((dt - dv) / total), float(dt), float(dv)


# ─── Graficos ─────────────────────────────────────────────────────────────────
def plotar_resultado(p_tapete, p_vidro, resultados, pasta_saida, nome_arquivo):
    fig = plt.figure(figsize=(20, 8))
    fig.suptitle(f'Classificacao Automatica — {nome_arquivo}',
                 fontsize=14, fontweight='bold', color='white')

    gs = fig.add_gridspec(1, 3, wspace=0.38)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    def plotar_scatter(ax, x_feat, y_feat, xlabel, ylabel, titulo):
        # Nuvem de referencia
        ax.scatter(p_tapete[x_feat]['todos'], p_tapete[y_feat]['todos'],
                   c=COR_TAPETE, alpha=0.25, s=30, label='Ref. Tapete')
        ax.scatter(p_vidro[x_feat]['todos'],  p_vidro[y_feat]['todos'],
                   c=COR_VIDRO,  alpha=0.25, s=30, label='Ref. Vidro')

        # Centros de cada classe (marcador X grande)
        ax.scatter(p_tapete[x_feat]['media'], p_tapete[y_feat]['media'],
                   c=COR_TAPETE, s=200, marker='X', zorder=6,
                   edgecolors='white', linewidths=1.5, label='Centro Tapete')
        ax.scatter(p_vidro[x_feat]['media'], p_vidro[y_feat]['media'],
                   c=COR_VIDRO,  s=200, marker='X', zorder=6,
                   edgecolors='white', linewidths=1.5, label='Centro Vidro')

        # Impactos do arquivo misturado (losango com numero)
        for i, r in enumerate(resultados):
            cor = COR_TAPETE if r['classe'] == 'TAPETE' else COR_VIDRO
            alpha = 0.6 + r['confianca'] * 0.4   # mais opaco = mais confiante
            ax.scatter(r[x_feat], r[y_feat], c=cor, s=130, marker='D',
                       zorder=7, edgecolors='white', linewidths=1.2, alpha=alpha)
            ax.annotate(f"#{i+1}", (r[x_feat], r[y_feat]),
                        textcoords='offset points', xytext=(6, 4),
                        fontsize=8, color=cor, fontweight='bold')

        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(titulo, color='#bbb', fontsize=10)
        ax.legend(fontsize=7.5, framealpha=0.3, loc='upper right')
        ax.grid(True)

    plotar_scatter(ax1, 'zcr', 'centroide_hz',
                   'ZCR (Zero Crossing Rate)', 'Centroide (Hz)',
                   'Vista 1: ZCR vs Centroide')

    plotar_scatter(ax2, 'zcr', 'rolloff_hz',
                   'ZCR (Zero Crossing Rate)', 'Rolloff 85% (Hz)',
                   'Vista 2: ZCR vs Rolloff')

    # Barras de confianca por impacto
    n   = len(resultados)
    pos = list(range(n))
    cores = [COR_TAPETE if r['classe'] == 'TAPETE' else COR_VIDRO for r in resultados]
    confs = [r['confianca'] * 100 for r in resultados]

    ax3.barh(pos, confs, color=cores, alpha=0.85, edgecolor='none', height=0.65)
    for i, r in enumerate(resultados):
        conf_str = f"{r['confianca']*100:.0f}%"
        flag = ' ?' if r['confianca'] < 0.25 else ''
        texto = f"#{i+1}  {r['time']:.2f}s  {r['classe']}  {conf_str}{flag}"
        ax3.text(1.5, i, texto, va='center', fontsize=8.5, color='white')

    ax3.set_xlim(0, 108)
    ax3.set_ylim(-0.7, n - 0.3)
    ax3.set_xlabel('Confianca (%)', fontsize=9)
    ax3.set_title('Resultado por Impacto  (? = baixa confianca)', color='#bbb', fontsize=10)
    ax3.set_yticks([])
    ax3.axvline(50, color='#888', linewidth=1, linestyle='--', alpha=0.7)
    ax3.grid(True, axis='x')

    os.makedirs(pasta_saida, exist_ok=True)
    caminho = os.path.join(pasta_saida, 'classificacao.png')
    plt.savefig(caminho, bbox_inches='tight')
    plt.close(fig)
    print(f"[>>] Grafico salvo: {caminho}")


# ─── Tabela no terminal ───────────────────────────────────────────────────────
def imprimir_tabela(resultados):
    print("\n" + "=" * 82)
    print(f"  {'#':>3}  {'Timestamp':>10}  {'Centroide':>10}  "
          f"{'Rolloff':>8}  {'ZCR':>7}  {'Classe':>8}  {'Confianca':>10}")
    print("-" * 82)

    contagem = {'TAPETE': 0, 'VIDRO': 0}
    for i, r in enumerate(resultados):
        flag = ' ?' if r['confianca'] < 0.25 else '  '
        print(f"  {i+1:>3}  {r['time']:>9.3f}s  "
              f"{r['centroide_hz']:>9.0f}Hz  "
              f"{r['rolloff_hz']:>7.0f}Hz  "
              f"{r['zcr']:>7.4f}  "
              f"{r['classe']:>8}  "
              f"{r['confianca']*100:>9.0f}%{flag}")
        contagem[r['classe']] += 1

    print("=" * 82)
    print(f"\n  TAPETE : {contagem['TAPETE']} impacto(s)")
    print(f"  VIDRO  : {contagem['VIDRO']} impacto(s)")
    print(f"\n  ? = confianca < 25% — verifique esses impactos manualmente")
    print(f"      (pode ser echo, ruido ou impacto atipico)\n")


# ─── Arquivos default ─────────────────────────────────────────────────────────
_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'audios')

DEFAULT_MISTURADO = os.path.join(_PASTA, 'Tapete e Vidro misturado.mp4')
DEFAULT_TAPETE    = [
    os.path.join(_PASTA, 'Tapete 1.mp4'),
    os.path.join(_PASTA, 'Tapete 2.mp4'),
]
DEFAULT_VIDRO     = [
    os.path.join(_PASTA, 'Vidro 1.mp4'),
    os.path.join(_PASTA, 'Vidro 2.mp4'),
]


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('misturado', nargs='?', default=DEFAULT_MISTURADO,
                        help='Audio misturado a classificar (default: Tapete e Vidro misturado.mp4)')
    parser.add_argument('--tapete', nargs='+', default=DEFAULT_TAPETE,
                        help='Arquivos de referencia de tapete')
    parser.add_argument('--vidro',  nargs='+', default=DEFAULT_VIDRO,
                        help='Arquivos de referencia de vidro')
    args = parser.parse_args()

    if not os.path.isfile(args.misturado):
        print(f"[ERRO] Arquivo nao encontrado: {args.misturado}")
        sys.exit(1)

    print()
    print("=" * 60)
    print("  Classificador de Impactos — Tapete vs Vidro")
    print("=" * 60)

    # Constroi perfis a partir das referencias
    p_tapete = construir_perfil(args.tapete, 'tapete')
    p_vidro  = construir_perfil(args.vidro,  'vidro')

    # Classifica o arquivo misturado
    print(f"\n[>>] Classificando: {os.path.basename(args.misturado)}")
    metricas_mix = extrair_metricas_arquivo(args.misturado)
    print(f"     {len(metricas_mix)} impacto(s) detectado(s)\n")

    resultados = []
    for m in metricas_mix:
        classe, conf, dt, dv = classificar_impacto(m, p_tapete, p_vidro)
        resultados.append({**m, 'classe': classe, 'confianca': conf,
                           'dist_tapete': dt, 'dist_vidro': dv})

    # Imprime tabela
    imprimir_tabela(resultados)

    # Gera grafico
    nome_base   = os.path.splitext(os.path.basename(args.misturado))[0]
    pasta_saida = f"classificacao_{nome_base}"
    plotar_resultado(p_tapete, p_vidro, resultados, pasta_saida,
                     os.path.basename(args.misturado))

    print(f"[OK] Concluido! Resultados em: {pasta_saida}/\n")


if __name__ == '__main__':
    main()
