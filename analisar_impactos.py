#!/usr/bin/env python3
"""
Analisador de Impactos de Audio - Padel
Detecta impactos em gravacoes e gera graficos comparativos

Uso:
    python analisar_impactos.py <arquivo.wav|.mp3>
    python analisar_impactos.py <arquivo.wav|.mp3> [limiar_db] [distancia_min_ms]

Exemplos:
    python analisar_impactos.py gravacao.wav
    python analisar_impactos.py gravacao.mp3 -25 150
"""

import sys
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')  # sem janela grafica — salva direto em arquivo
import matplotlib.pyplot as plt
import librosa
import librosa.display

warnings.filterwarnings('ignore')

# ─── Configuracoes visuais ────────────────────────────────────────────────────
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

CORES = ['#4fc3f7', '#ef5350', '#66bb6a', '#ffa726', '#ab47bc', '#26c6da']


# ─── Carregamento ─────────────────────────────────────────────────────────────
def carregar_audio(caminho):
    print(f"\n[>>] Carregando: {caminho}")
    y, sr = librosa.load(caminho, sr=None, mono=True)
    duracao = len(y) / sr
    print(f"     Duracao: {duracao:.2f}s | {sr} Hz | {len(y)} amostras")
    return y, sr


# ─── Deteccao de impactos ─────────────────────────────────────────────────────
def detectar_impactos(y, sr, limiar_db=-20.0, distancia_min_ms=100.0):
    """
    Detecta onsets (impactos) usando librosa e filtra por:
    - Amplitude minima (limiar_db)
    - Distancia minima entre impactos (distancia_min_ms)
    """
    print(f"\n[>>] Detectando impactos (limiar={limiar_db} dB, dist_min={distancia_min_ms} ms)...")

    hop_length = 128

    # Deteccao de onsets
    onset_frames = librosa.onset.onset_detect(
        y=y,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,
        units='frames'
    )

    onset_samples = librosa.frames_to_samples(onset_frames, hop_length=hop_length)
    onset_times   = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length)

    dist_min_amostras = int((distancia_min_ms / 1000.0) * sr)
    amp_max_global = np.max(np.abs(y)) if np.max(np.abs(y)) > 0 else 1.0

    impactos = []
    ultimo_sample = -dist_min_amostras

    for sample, time in zip(onset_samples, onset_times):
        if sample - ultimo_sample < dist_min_amostras:
            continue

        # Janela de analise: 5 ms antes ate 50 ms apos o onset
        pre  = int(0.005 * sr)
        pos  = int(0.050 * sr)
        ini  = max(0, sample - pre)
        fim  = min(len(y), sample + pos)
        trecho = y[ini:fim]

        if len(trecho) == 0:
            continue

        amp_pico = float(np.max(np.abs(trecho)))
        amp_db   = 20.0 * np.log10(amp_pico / amp_max_global + 1e-10)

        if amp_db < limiar_db:
            continue

        impactos.append({
            'sample':       sample,
            'time':         float(time),
            'amplitude_db': amp_db,
        })
        ultimo_sample = sample

    print(f"     {len(impactos)} impacto(s) detectado(s)")
    return impactos


# ─── Extracao de janela ───────────────────────────────────────────────────────
def extrair_janela(y, sr, sample, duracao_ms=80.0):
    """Extrai uma janela de 'duracao_ms' ms centrada um pouco apos o onset."""
    pre_ms = 5.0
    pre    = int((pre_ms / 1000.0) * sr)
    total  = int((duracao_ms / 1000.0) * sr)

    ini = max(0, sample - pre)
    fim = min(len(y), ini + total)
    janela = y[ini:fim]

    # Aplica fade-out nos ultimos 10% para evitar borda abrupta na FFT
    fade_n = max(1, int(len(janela) * 0.10))
    fade   = np.linspace(1.0, 0.0, fade_n)
    janela = janela.copy()
    janela[-fade_n:] *= fade

    return janela


# ─── FFT ──────────────────────────────────────────────────────────────────────
def calcular_fft(janela, sr):
    n = len(janela)
    if n == 0:
        return np.array([0.0]), np.array([-100.0])

    janela_w = janela * np.hanning(n)
    fft_vals  = np.abs(np.fft.rfft(janela_w))
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    fft_db    = 20.0 * np.log10(fft_vals + 1e-10)
    return fft_freqs, fft_db


# ─── Metricas ─────────────────────────────────────────────────────────────────
def calcular_metricas(janela, sr):
    if len(janela) == 0:
        return {}

    amp_pico  = float(np.max(np.abs(janela)))
    rms       = float(np.sqrt(np.mean(janela ** 2)))
    amp_db    = 20.0 * np.log10(amp_pico + 1e-10)
    rms_db    = 20.0 * np.log10(rms + 1e-10)

    centroide = librosa.feature.spectral_centroid(y=janela, sr=sr)[0]
    zcr       = librosa.feature.zero_crossing_rate(janela)[0]

    # Rolloff: frequencia abaixo da qual esta 85% da energia
    rolloff   = librosa.feature.spectral_rolloff(y=janela, sr=sr, roll_percent=0.85)[0]

    return {
        'amplitude_db':  amp_db,
        'rms_db':        rms_db,
        'centroide_hz':  float(np.mean(centroide)),
        'zcr':           float(np.mean(zcr)),
        'rolloff_hz':    float(np.mean(rolloff)),
    }


# ─── Graficos individuais ─────────────────────────────────────────────────────
def plotar_impacto_individual(imp_data, idx, pasta):
    janela = imp_data['janela']
    sr     = imp_data['sr']
    m      = imp_data['metricas']
    cor    = CORES[idx % len(CORES)]

    n = len(janela)
    t_ms = np.linspace(0, n / sr * 1000.0, n)
    freqs, fft_db = calcular_fft(janela, sr)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    fig.suptitle(
        f'Impacto #{idx + 1}  —  t = {imp_data["time"]:.3f} s  |  Pico: {m["amplitude_db"]:.1f} dB',
        fontsize=13, fontweight='bold', color='white'
    )

    # Forma de onda
    ax1 = axes[0]
    ax1.plot(t_ms, janela, color=cor, linewidth=0.9)
    ax1.axhline(0, color='#555', linewidth=0.6)
    ax1.fill_between(t_ms, janela, 0, alpha=0.15, color=cor)
    ax1.set_xlabel('Tempo (ms)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Forma de Onda', color='#bbb', fontsize=10)
    ax1.grid(True)
    ax1.set_xlim([0, t_ms[-1]])

    # FFT
    ax2 = axes[1]
    freq_max = min(8000, sr // 2)
    mascara  = freqs <= freq_max
    ax2.plot(freqs[mascara], fft_db[mascara], color=cor, linewidth=0.9)
    ax2.fill_between(freqs[mascara], fft_db[mascara], fft_db[mascara].min(),
                     alpha=0.15, color=cor)
    ax2.axvline(m['centroide_hz'], color='yellow', linewidth=1.0, linestyle='--',
                label=f'Centroide: {m["centroide_hz"]:.0f} Hz')
    ax2.axvline(m['rolloff_hz'],   color='orange',  linewidth=1.0, linestyle=':',
                label=f'Rolloff 85%: {m["rolloff_hz"]:.0f} Hz')
    ax2.set_xlabel('Frequencia (Hz)')
    ax2.set_ylabel('Magnitude (dB)')
    ax2.set_title('Espectro de Frequencias (FFT)', color='#bbb', fontsize=10)
    ax2.legend(fontsize=8, framealpha=0.3)
    ax2.grid(True)
    ax2.set_xlim([0, freq_max])

    # Rodape com metricas
    rodape = (f"Pico: {m['amplitude_db']:.1f} dB  |  "
              f"RMS: {m['rms_db']:.1f} dB  |  "
              f"Centroide: {m['centroide_hz']:.0f} Hz  |  "
              f"Rolloff: {m['rolloff_hz']:.0f} Hz  |  "
              f"ZCR: {m['zcr']:.4f}")
    fig.text(0.5, 0.01, rodape, ha='center', fontsize=8.5, color='#aaa',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#222', alpha=0.7))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    caminho = os.path.join(pasta, f'impacto_{idx + 1:02d}.png')
    plt.savefig(caminho, bbox_inches='tight')
    plt.close(fig)
    print(f"     Salvo: {caminho}")


# ─── Grafico comparativo ──────────────────────────────────────────────────────
def plotar_comparativo(impactos_data, pasta, nome_arquivo):
    n = len(impactos_data)
    if n < 2:
        print("     Apenas 1 impacto — grafico comparativo pulado.")
        return

    freq_max = min(8000, impactos_data[0]['sr'] // 2)
    fig, axes = plt.subplots(2, n, figsize=(max(6, 5 * n), 9))
    fig.suptitle(
        f'Comparativo de Impactos — {nome_arquivo}',
        fontsize=14, fontweight='bold', color='white'
    )

    for i, imp in enumerate(impactos_data):
        janela = imp['janela']
        sr     = imp['sr']
        m      = imp['metricas']
        cor    = CORES[i % len(CORES)]

        t_ms  = np.linspace(0, len(janela) / sr * 1000.0, len(janela))
        freqs, fft_db = calcular_fft(janela, sr)

        # Forma de onda (linha de cima)
        ax_w = axes[0][i] if n > 1 else axes[0]
        ax_w.plot(t_ms, janela, color=cor, linewidth=0.8)
        ax_w.fill_between(t_ms, janela, 0, alpha=0.12, color=cor)
        ax_w.axhline(0, color='#555', linewidth=0.5)
        ax_w.set_title(
            f'Impacto #{i + 1}\nt={imp["time"]:.3f}s | {m["amplitude_db"]:.1f} dB',
            fontsize=9, color='white'
        )
        ax_w.set_xlabel('ms', fontsize=8)
        if i == 0:
            ax_w.set_ylabel('Amplitude', fontsize=8)
        ax_w.grid(True)
        ax_w.set_xlim([0, t_ms[-1]])

        # FFT (linha de baixo)
        ax_f = axes[1][i] if n > 1 else axes[1]
        mascara = freqs <= freq_max
        ax_f.plot(freqs[mascara], fft_db[mascara], color=cor, linewidth=0.8)
        ax_f.fill_between(freqs[mascara], fft_db[mascara], fft_db[mascara].min(),
                          alpha=0.12, color=cor)
        ax_f.axvline(m['centroide_hz'], color='yellow', linewidth=1.0, linestyle='--')
        ax_f.set_title(
            f'Centroide: {m["centroide_hz"]:.0f} Hz\n'
            f'Rolloff: {m["rolloff_hz"]:.0f} Hz | ZCR: {m["zcr"]:.4f}',
            fontsize=9, color='#ccc'
        )
        ax_f.set_xlabel('Hz', fontsize=8)
        if i == 0:
            ax_f.set_ylabel('dB', fontsize=8)
        ax_f.grid(True)
        ax_f.set_xlim([0, freq_max])

    plt.tight_layout()
    caminho = os.path.join(pasta, 'comparativo_impactos.png')
    plt.savefig(caminho, bbox_inches='tight')
    plt.close(fig)
    print(f"     Salvo: {caminho}")


# ─── Visao geral do audio completo ───────────────────────────────────────────
def plotar_visao_geral(y, sr, impactos, pasta, nome_arquivo):
    hop = 512
    rms     = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_db  = librosa.amplitude_to_db(rms, ref=np.max)
    t_full  = np.linspace(0, len(y) / sr, len(y))
    t_rms   = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=False)
    fig.suptitle(f'Visao Geral do Audio — {nome_arquivo}', fontsize=13,
                 fontweight='bold', color='white')

    # Forma de onda completa
    ax1.plot(t_full, y, color='#4fc3f7', linewidth=0.3, alpha=0.85)
    amp_max = max(np.max(np.abs(y)), 1e-6)
    for i, imp in enumerate(impactos):
        cor = CORES[i % len(CORES)]
        ax1.axvline(imp['time'], color=cor, linewidth=1.5, alpha=0.9)
        ax1.text(imp['time'], amp_max * 0.88, f'#{i + 1}',
                 color=cor, fontsize=8, ha='center', fontweight='bold')
    ax1.axhline(0, color='#333', linewidth=0.5)
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Forma de Onda Completa com Marcadores de Impacto', color='#bbb', fontsize=10)
    ax1.grid(True)

    # Energia RMS
    ax2.plot(t_rms, rms_db, color='#ffa726', linewidth=1.0)
    ax2.fill_between(t_rms, rms_db, rms_db.min(), alpha=0.2, color='#ffa726')
    for i, imp in enumerate(impactos):
        cor = CORES[i % len(CORES)]
        ax2.axvline(imp['time'], color=cor, linewidth=1.5, alpha=0.9)
    ax2.set_xlabel('Tempo (s)')
    ax2.set_ylabel('Energia (dB)')
    ax2.set_title('Energia RMS ao Longo do Tempo', color='#bbb', fontsize=10)
    ax2.grid(True)

    plt.tight_layout()
    caminho = os.path.join(pasta, 'visao_geral.png')
    plt.savefig(caminho, bbox_inches='tight')
    plt.close(fig)
    print(f"     Salvo: {caminho}")


# ─── Resumo no terminal ───────────────────────────────────────────────────────
def imprimir_resumo(impactos_data):
    print("\n" + "=" * 72)
    print(f"  {'#':>3}  {'Timestamp':>10}  {'Pico dB':>8}  {'RMS dB':>7}  "
          f"{'Centroide Hz':>12}  {'Rolloff Hz':>10}  {'ZCR':>7}")
    print("-" * 72)

    for i, imp in enumerate(impactos_data):
        m = imp['metricas']
        print(f"  {i + 1:>3}  {imp['time']:>9.3f}s  "
              f"{m['amplitude_db']:>8.1f}  "
              f"{m['rms_db']:>7.1f}  "
              f"{m['centroide_hz']:>12.0f}  "
              f"{m['rolloff_hz']:>10.0f}  "
              f"{m['zcr']:>7.4f}")

    print("=" * 72)

    if len(impactos_data) >= 2:
        centroides = [d['metricas']['centroide_hz'] for d in impactos_data]
        rolloffs   = [d['metricas']['rolloff_hz']   for d in impactos_data]
        zcrs       = [d['metricas']['zcr']           for d in impactos_data]

        print(f"\n  Variacao entre impactos:")
        print(f"    Centroide espectral : {min(centroides):.0f} Hz  ->  {max(centroides):.0f} Hz "
              f"  (delta: {max(centroides) - min(centroides):.0f} Hz)")
        print(f"    Rolloff 85%%         : {min(rolloffs):.0f} Hz  ->  {max(rolloffs):.0f} Hz "
              f"  (delta: {max(rolloffs) - min(rolloffs):.0f} Hz)")
        print(f"    ZCR                 : {min(zcrs):.4f}  ->  {max(zcrs):.4f} "
              f"  (delta: {max(zcrs) - min(zcrs):.4f})")

        # Heuristica simples de separabilidade
        ratio_centroide = max(centroides) / (min(centroides) + 1e-6)
        if ratio_centroide > 1.5 or (max(zcrs) - min(zcrs)) > 0.05:
            print("\n  [OK] PADROES VISIVELMENTE DISTINTOS — "
                  "um sensor conseguiria diferenciar os impactos.")
        elif ratio_centroide > 1.2:
            print("\n  [~]  Diferenca moderada — verifique os graficos para confirmar.")
        else:
            print("\n  [!]  Padroes similares — diferenca sutil nos dados numericos. "
                  "Verifique os graficos.")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    caminho_audio    = sys.argv[1]
    limiar_db        = float(sys.argv[2]) if len(sys.argv) > 2 else -20.0
    distancia_min_ms = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0

    if not os.path.isfile(caminho_audio):
        print(f"[ERRO] Arquivo nao encontrado: {caminho_audio}")
        sys.exit(1)

    ext = os.path.splitext(caminho_audio)[1].lower()
    if ext not in ('.wav', '.mp3', '.ogg', '.flac', '.m4a'):
        print(f"[AVISO] Extensao '{ext}' pode nao ser suportada. "
              "Recomendado: .wav ou .mp3")

    # Pasta de saida
    nome_base   = os.path.splitext(os.path.basename(caminho_audio))[0]
    pasta_saida = f"analise_{nome_base}"
    os.makedirs(pasta_saida, exist_ok=True)
    print(f"\n[>>] Resultados serao salvos em: {pasta_saida}/")

    # Pipeline principal
    y, sr = carregar_audio(caminho_audio)

    impactos = detectar_impactos(y, sr,
                                  limiar_db=limiar_db,
                                  distancia_min_ms=distancia_min_ms)

    if not impactos:
        print("\n[!] Nenhum impacto detectado.")
        print("    Tente diminuir o limiar_db (ex: -30) ou a distancia_min_ms (ex: 50).")
        sys.exit(0)

    # Processar cada impacto
    print(f"\n[>>] Processando {len(impactos)} impacto(s)...")
    impactos_data = []

    for i, imp in enumerate(impactos):
        janela   = extrair_janela(y, sr, imp['sample'])
        metricas = calcular_metricas(janela, sr)
        dados = {
            'time':     imp['time'],
            'sample':   imp['sample'],
            'janela':   janela,
            'sr':       sr,
            'metricas': metricas,
        }
        impactos_data.append(dados)
        plotar_impacto_individual(dados, i, pasta_saida)

    # Graficos globais
    print(f"\n[>>] Gerando visao geral e comparativo...")
    plotar_visao_geral(y, sr, impactos, pasta_saida,
                       os.path.basename(caminho_audio))
    plotar_comparativo(impactos_data, pasta_saida,
                       os.path.basename(caminho_audio))

    # Resumo no terminal
    imprimir_resumo(impactos_data)

    print(f"\n[OK] Analise concluida! {len(impactos_data)} impacto(s) processado(s).")
    print(f"     Arquivos em: {pasta_saida}/\n")


if __name__ == '__main__':
    main()
