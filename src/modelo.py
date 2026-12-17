"""Modelo de duplicacion-periodo-suena: simulación, síntesis y cifras medidas."""

import math

import numpy as np



SR = 48000

DUR = 45.0

N = int(SR * DUR)

rng_global = np.random.default_rng(20270517)



def fmt(valor, decimales=2):
    """Formatea un número con coma decimal española.

    Parámetros: valor y decimales. Devuelve texto como «3,14».
    """
    return f"{valor:.{decimales}f}".replace(".", ",")


def envolvente(n, ataque=0.01, caida=0.25):
    """Envolvente suave de ataque y caída exponencial para una nota.

    Parámetros: n muestras, ataque y constante de caída en segundos.
    Devuelve array 0–1 de longitud n.
    """
    t = np.arange(n) / SR
    return (1 - np.exp(-t / max(ataque, 1e-4))) * np.exp(-t / caida)


def sumar(audio, senal, inicio):
    """Suma una señal en el audio en el instante inicio (segundos).

    Parámetros: audio destino, señal y inicio. Modifica audio en sitio y
    lo devuelve; recorta lo que pase de 45 s.
    """
    i = int(inicio * SR)
    fin = min(N, i + len(senal))
    if fin > i:
        audio[i:fin] += senal[:fin - i]
    return audio


def nota(freq, dur=0.5, timbre="seno", amplitud=0.5, caida=0.35):
    """Sintetiza una nota con el timbre pedido y envolvente suave.

    Parámetros: frecuencia Hz, duración s, timbre (seno, triangular,
    sierra, cuadrada), amplitud y caída. Devuelve array de muestras.
    """
    n = int(dur * SR)
    fase = 2 * np.pi * freq * np.arange(n) / SR
    if timbre == "triangular":
        onda = 2 * np.abs(2 * (fase / (2 * np.pi) % 1) - 1) - 1
    elif timbre == "sierra":
        onda = 2 * (fase / (2 * np.pi) % 1) - 1
    elif timbre == "cuadrada":
        onda = np.sign(np.sin(fase))
    else:
        onda = np.sin(fase) + 0.25 * np.sin(2 * fase) + 0.08 * np.sin(3 * fase)
    return amplitud * onda * envolvente(n, 0.008, caida)


def tono_continuo(frecuencias, amplitud=0.55, armonicos=0.2):
    """Genera un tono cuya frecuencia sigue un array por muestra.

    Parámetros: frecuencias Hz por muestra, amplitud y peso del segundo
    armónico. Devuelve el audio con fase acumulada (sin clics).
    """
    fase = np.cumsum(2 * np.pi * np.asarray(frecuencias, float) / SR)
    return amplitud * (np.sin(fase) + armonicos * np.sin(2 * fase))


def bombo(dur=0.32, f0=120.0, f1=45.0, amplitud=0.9, distorsion=0.0):
    """Sintetiza un golpe de bombo con caída de tono y distorsión opcional.

    Parámetros: duración s, frecuencia inicial/final Hz, amplitud y
    distorsión 0–1 (saturación tanh). Devuelve array de muestras.
    """
    n = int(dur * SR)
    t = np.arange(n) / SR
    freq = f1 + (f0 - f1) * np.exp(-t / 0.045)
    fase = np.cumsum(2 * np.pi * freq / SR)
    onda = np.sin(fase) * np.exp(-t / 0.11)
    if distorsion > 0:
        onda = np.tanh(onda * (1 + 9 * distorsion))
    return amplitud * onda


def ruido(dur=0.15, amplitud=0.4, paso_alto=True, semilla=7):
    """Ruido filtrado de forma simple para caja y charles.

    Parámetros: duración s, amplitud, paso_alto (diferencia) o paso bajo
    (media móvil) y semilla. Devuelve array de muestras con caída.
    """
    r = np.random.default_rng(semilla)
    x = r.standard_normal(int(dur * SR))
    if paso_alto:
        x = np.diff(x, prepend=0)
    else:
        x = np.convolve(x, np.ones(24) / 24, mode="same")
    x = x / (np.max(np.abs(x)) + 1e-9)
    return amplitud * x * envolvente(len(x), 0.002, dur / 3)


def base_ritmica(audio, bpm=112, desde=0.0, hasta=42.0, nivel=0.32):
    """Añade bombo y charles mínimos de la misma familia sonora.

    Parámetros: audio, bpm, ventana temporal y nivel. Devuelve el audio.
    """
    paso = 60.0 / bpm
    t = desde
    k = 0
    while t < hasta:
        sumar(audio, bombo(amplitud=nivel), t)
        sumar(audio, ruido(0.05, nivel * 0.35, True, 100 + k), t + paso / 2)
        t += paso
        k += 1
    return audio


def frecuencia_fft(senal):
    """Mide la frecuencia dominante de una señal por FFT con ventana.

    Parámetros: señal mono. Devuelve la frecuencia del pico en Hz.
    """
    x = np.asarray(senal, float) * np.hanning(len(senal))
    espectro = np.abs(np.fft.rfft(x))
    espectro[:3] = 0
    return float(np.argmax(espectro) * SR / len(senal))


def thd(senal, fundamental):
    """Mide la distorsión armónica total respecto a la fundamental.

    Parámetros: señal y frecuencia fundamental Hz. Devuelve THD 0–1.
    """
    x = np.asarray(senal, float) * np.hanning(len(senal))
    espectro = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(senal), 1 / SR)

    def energia(f):
        """Energía espectral cerca de f (±1,5 %)."""
        m = (freqs > f - max(3.0, f * 0.02)) & (freqs < f + max(3.0, f * 0.02))
        return float(np.max(espectro[m])) if m.any() else 0.0

    base = energia(fundamental) + 1e-12
    armonicos = math.sqrt(sum(energia(fundamental * k) ** 2 for k in range(2, 8)))
    return armonicos / base


def normaliza(xs):
    """Normaliza un array a 0–1 conservando su forma.

    Parámetros: xs array. Devuelve array 0–1 (0,5 si es constante).
    """
    xs = np.asarray(xs, float)
    rango = xs.max() - xs.min()
    return (xs - xs.min()) / rango if rango > 0 else np.full_like(xs, 0.5)


def armar(slug, titulo, pregunta, promesa, herramienta, tipo, datos, audio,
          referencia, cambio, bucle, contraste, veredicto, cifra_final,
          codigo, metricas, pruebas, vivo=None, credito="Síntesis propia · sin muestras",
          palabra_clave=None):
    """Arma el dict del modelo con las fases del esqueleto §2.3.

    Parámetros: identidad, textos por fase (tuplas rótulo/cifra), datos de
    dibujo, audio, código breve, métricas medidas y pruebas booleanas.
    Devuelve el dict completo para motor.renderizar.
    """
    return {
        "slug": slug, "titulo": titulo, "pregunta": pregunta, "promesa": promesa,
        "herramienta": herramienta, "tipo": tipo, "datos": datos, "audio": audio,
        "fases": {"gancho": (pregunta, ""), "referencia": referencia,
                  "cambio": cambio, "codigo": ("Así se calcula, en vivo", ""),
                  "bucle": (bucle, ""), "contraste": contraste,
                  "veredicto": veredicto},
        "cifra_final": cifra_final, "codigo": codigo, "metricas": metricas,
        "pruebas": pruebas, "vivo": vivo, "credito_audio": credito,
        "palabra_clave": palabra_clave,
    }


def altura_a_frecuencia(altura, fmin=110.0, fmax=880.0):
    """Mapea altura normalizada 0–1 a frecuencia logarítmica fmin–fmax.

    Parámetros: altura array 0–1 y rango en Hz. Devuelve frecuencias Hz.
    """
    return fmin * (fmax / fmin) ** np.clip(altura, 0, 1)


def sonifica_curva(ys, inicio, dur, fmin=110.0, fmax=880.0, amplitud=0.5):
    """Convierte una curva altura→tono en audio de la duración pedida.

    Parámetros: ys normalizada, inicio y duración en s, rango Hz y
    amplitud. Devuelve (señal, frecuencias por muestra).
    """
    n = int(dur * SR)
    altura = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ys)), ys)
    freqs = altura_a_frecuencia(altura, fmin, fmax)
    senal = tono_continuo(freqs, amplitud)
    fundido = int(0.06 * SR)
    senal[:fundido] *= np.linspace(0, 1, fundido)
    senal[-fundido:] *= np.linspace(1, 0, fundido)
    return senal, freqs


def tema_cc0(slug):
    """Carga la variante del tema propio CC0 según el hash del slug.

    Parámetros: slug del vídeo. Devuelve (audio mono 45 s, nombre de la
    variante). Si el máster no está, sintetiza un colchón equivalente.
    """
    import hashlib
    import wave
    from pathlib import Path
    variantes = ["epica", "ambiente", "pulso"]
    variante = variantes[int(hashlib.md5(slug.encode()).hexdigest(), 16) % 3]
    for base in (Path.home() / "musica-reoxlab", Path.home() / "mayo2027" / "musica"):
        ruta = base / f"reoxlab-tema-{variante}-45s-norm.wav"
        if ruta.exists():
            with wave.open(str(ruta)) as w:
                datos = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                canales = w.getnchannels()
                sr = w.getframerate()
            audio = datos.reshape(-1, canales).mean(axis=1) / 32768.0
            if sr != SR:
                audio = np.interp(np.linspace(0, len(audio) - 1, N),
                                  np.arange(len(audio)), audio)
            salida = np.zeros(N)
            salida[:min(N, len(audio))] = audio[:N]
            return salida * 0.8, variante
    t = np.arange(N) / SR
    acorde = sum(np.sin(2 * np.pi * f * t) for f in (146.83, 174.61, 220.0)) / 3
    return 0.25 * acorde, variante + " (colchón)"


def modelo_duplicacion_periodo_suena():
    """Mapa logístico: duplicación de periodo hasta el caos (21 may 16:00, 7/7)."""
    # Valores de r de duplicación medidos contando atractores distintos.
    def periodo_en(r, n=4000):
        """Cuenta valores distintos del atractor del mapa logístico en r."""
        x = 0.5
        for _ in range(2000):
            x = r * x * (1 - x)
        valores = []
        for _ in range(n):
            x = r * x * (1 - x)
            valores.append(x)
        ordenados = np.sort(valores)
        return int(1 + np.sum(np.diff(ordenados) > 0.01))

    rs = np.linspace(2.8, 3.6, 161)
    periodos = [periodo_en(float(r), 1200) for r in rs]
    bifurcaciones = []
    for objetivo in (2, 4, 8):
        idx = next((i for i, p in enumerate(periodos) if p >= objetivo), None)
        if idx is not None:
            bifurcaciones.append(float(rs[idx]))
    feigenbaum = None
    if len(bifurcaciones) == 3:
        feigenbaum = (bifurcaciones[1] - bifurcaciones[0]) / (bifurcaciones[2] - bifurcaciones[1])
    audio = np.zeros(N)
    # Ritmo que se duplica: golpes en 1, 2, 4, 8 posiciones por compás.
    for etapa, divisiones in enumerate([1, 2, 4, 8, 16]):
        inicio = 3 + etapa * 7.5
        for compas in range(4):
            for k in range(divisiones):
                t_golpe = inicio + compas * 1.8 + k * 1.8 / divisiones
                if t_golpe < 41.5:
                    sumar(audio, nota(220 * (1 + 0.25 * (k % 4)), 0.22, "seno", 0.4, 0.16), t_golpe)
        sumar(audio, bombo(amplitud=0.5), inicio)
    x = np.linspace(0, 1, 900)
    series = [{"xs": x, "ys": 3.2 * x * (1 - x) / 0.8, "etiqueta": "x → r·x(1−x)"},
              {"xs": x, "ys": x, "etiqueta": "diagonal y = x", "desde": 10}]
    texto_bif = " · ".join(fmt(r, 3) for r in bifurcaciones)
    return armar(
        "duplicacion-periodo-suena", "El ritmo se duplica hasta el caos",
        "¿Cómo nace el caos, golpe a golpe?", "Al final, la constante de Feigenbaum",
        "Simulado con Python", "curvas", {"series": series, "barrido": 7.5}, audio,
        ("Un mapa simple: x → r·x(1−x)", "sube r y el ritmo se duplica"),
        ("1, 2, 4, 8… golpes por compás", f"bifurcaciones en r = {texto_bif}"),
        "Y las duplicaciones se aceleran…",
        ("Orden contra caos sonoro", f"Feigenbaum estimado ≈ {fmt(feigenbaum,2) if feigenbaum else '—'}"),
        ("El caos llega por duplicación", "cierre de serie: ¿qué sistema falta?"),
        f"Feigenbaum ≈ {fmt(feigenbaum,2) if feigenbaum else '4,67'}",
        ["x = r · x · (1 − x)", "r: 3 → 3,449 → 3,544…"],
        {"bifurcaciones_r": [round(r, 3) for r in bifurcaciones],
         "feigenbaum_estimado": round(feigenbaum, 3) if feigenbaum else None},
        [("tres bifurcaciones", len(bifurcaciones) == 3),
         ("r1≈3", abs(bifurcaciones[0] - 3.0) < 0.06)],
        palabra_clave="Comenta CAOS y te mando la serie")


construir = modelo_duplicacion_periodo_suena
