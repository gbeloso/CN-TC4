"""
TC4 - Parte 3: Aedes aegypti, sazonalidade e controle  --  arquivo-base
"""
import csv
import math
from pathlib import Path
import numpy as np

T0 = 70            # semana de inicio da soltura
OMEGA = 2 * np.pi / 52
L = 5.0            # limiar de baixo risco (ovos por armadilha)


def le_dados(arquivo):
    """Devolve (sem, imo, sem_gene, n, k). Semanas sem coleta NAO entram em sem/imo."""
    sem, imo, sg, n, k = [], [], [], [], []
    with open(arquivo) as f:
        for linha in csv.DictReader(f):
            s = int(linha["semana"])
            if linha["imo"] != "":
                sem.append(s); imo.append(float(linha["imo"]))
            if linha["k_gene"] != "":
                sg.append(s); n.append(int(linha["n_amostra"])); k.append(int(linha["k_gene"]))
    return (np.array(sem, float), np.array(imo), np.array(sg, float),
            np.array(n, float), np.array(k, float))


def gauss_pivoteamento(A, b):
    """Resolve Ax=b por eliminacao de Gauss com pivotamento parcial."""
    A = np.array(A, dtype=float, copy=True)
    b = np.array(b, dtype=float, copy=True)
    n = len(b)
    for j in range(n):
        pivo = j + np.argmax(np.abs(A[j:, j]))
        if A[pivo, j] == 0:
            raise ValueError("Sistema singular")
        A[[j, pivo]] = A[[pivo, j]]
        b[[j, pivo]] = b[[pivo, j]]
        for i in range(j + 1, n):
            fator = A[i, j] / A[j, j]
            A[i, j:] -= fator * A[j, j:]
            b[i] -= fator * b[j]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def matriz_sazonal(t):
    return np.column_stack((np.ones_like(t), np.cos(OMEGA*t), np.sin(OMEGA*t)))


def questao_1(t, y, semanas, destino):
    antes = t < T0
    X = matriz_sazonal(t[antes])
    y_antes = y[antes]
    coef = gauss_pivoteamento(X.T @ X, X.T @ y_antes)
    referencia = np.linalg.lstsq(X, y_antes, rcond=None)[0]
    diferenca = np.max(np.abs(coef - referencia))
    residuos = y_antes - X @ coef
    S = residuos @ residuos
    a0, a1, a2 = coef
    amplitude = math.hypot(a1, a2)
    pico = (math.atan2(a2, a1) / OMEGA) % 52
    print(f"Q1: {len(y_antes)} observacoes antes da soltura")
    print(f"a0 = {a0:.4g}, a1 = {a1:.4g}, a2 = {a2:.4g}, S = {S:.4g}")
    print(f"A = {amplitude:.4g}, semana de pico = {pico:.2f}")
    print(f"Maior diferenca em relacao a lstsq: {diferenca:.4g}")

    grafico_sazonal(t, y, semanas, matriz_sazonal(semanas) @ coef, destino)
    return coef


def grafico_sazonal(t, y, semanas, ajuste, destino):
    """Gera um SVG vetorial para o relatório."""
    esquerda, topo, largura, altura = 85, 60, 785, 290
    teto = math.ceil(max(y.max(), ajuste.max()) / 20) * 20

    def x(semana):
        return esquerda + largura * (semana - semanas[0]) / (semanas[-1] - semanas[0])

    def py(imo):
        return topo + altura * (1 - imo / teto)

    partes = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 450" width="910" height="450">',
        '<rect width="910" height="450" fill="white"/>',
        '<g font-family="Arial,sans-serif" font-size="14" fill="#172b45">',
        '<text x="85" y="31" font-size="21" font-weight="bold">Sazonalidade do IMO</text>',
        '<text x="22" y="206" transform="rotate(-90 22 206)" text-anchor="middle">IMO (ovos/armadilha)</text>',
    ]
    for imo in range(0, teto + 1, 20):
        yy = py(imo)
        partes.append(f'<path d="M85 {yy:g}H870" stroke="#dce3eb"/>')
        partes.append(f'<text x="75" y="{yy+5:g}" text-anchor="end">{imo}</text>')
    for semana in (1, 26, 52, 70, 104, 130, 156):
        partes.append(f'<text x="{x(semana):.2f}" y="373" text-anchor="middle">{semana}</text>')
    partes.append('<text x="477" y="396" text-anchor="middle">Semana</text>')
    partes.append(f'<path d="M{x(T0):.2f} 60V350" stroke="#7c600a" stroke-dasharray="3 4"/>')
    for semana, imo in zip(t, y):
        cor = "#236397" if semana < T0 else "#b0472c"
        partes.append(f'<circle cx="{x(semana):.2f}" cy="{py(imo):.2f}" r="2.8" fill="{cor}"/>')
    for mascara, traco in ((semanas <= T0, "none"), (semanas >= T0, "7 5")):
        pontos = " ".join(f"{x(u):.2f},{py(v):.2f}" for u, v in zip(semanas[mascara], ajuste[mascara]))
        partes.append(f'<polyline points="{pontos}" fill="none" stroke="#172b45" stroke-width="2" stroke-dasharray="{traco}"/>')
    partes.extend([
        '<text x="85" y="426" fill="#236397">● IMO antes</text>',
        '<text x="207" y="426" fill="#b0472c">● IMO depois</text>',
        '<text x="339" y="426">━ Ajuste</text>',
        '<text x="445" y="426">┄ Projeção sem controle</text>',
        '<text x="662" y="426" fill="#7c600a">┊ Início da soltura</text>',
        '</g></svg>',
    ])
    destino.write_text("\n".join(partes), encoding="utf-8")


def questao_2(t, y, coef, destino, limiar=L):
    depois = t >= T0
    semanas = t[depois]
    X = np.column_stack((np.ones_like(semanas), semanas - T0))
    z = np.log(y[depois] / (matriz_sazonal(semanas) @ coef))
    b0, b1 = gauss_pivoteamento(X.T @ X, X.T @ z)
    a0, a1, a2 = coef
    amplitude = math.hypot(a1, a2)

    def g(u):
        sazonal = a0 + a1*np.cos(OMEGA*u) + a2*np.sin(OMEGA*u)
        return sazonal * np.exp(b0 + b1*(u-T0)) - limiar

    def derivada(u):
        c, s = math.cos(OMEGA*u), math.sin(OMEGA*u)
        sazonal = a0 + a1*c + a2*s
        return math.exp(b0 + b1*(u-T0)) * (OMEGA*(-a1*s + a2*c) + b1*sazonal)

    grade = np.arange(T0, 401)
    valores = g(grade)
    raizes = []
    for esquerda, direita, ge, gd in zip(grade[:-1], grade[1:], valores[:-1], valores[1:]):
        if ge == 0:
            raizes.append((float(esquerda), 0))
        if ge * gd >= 0:
            continue
        x = (esquerda + direita) / 2
        for i in range(1, 101):
            proximo = x - g(x) / derivada(x)
            if abs(proximo - x) <= 1e-10 and abs(g(proximo)) <= 1e-10:
                raizes.append((proximo, i))
                break
            if not esquerda < proximo < direita:
                proximo = (esquerda + direita) / 2
            gp = g(proximo)
            if abs(proximo - x) <= 1e-10 and abs(gp) <= 1e-10:
                raizes.append((proximo, i))
                break
            if ge * gp > 0:
                esquerda, ge = proximo, gp
            else:
                direita = proximo
            x = proximo
        else:
            raise RuntimeError("Newton não convergiu no intervalo")
    if valores[-1] == 0:
        raizes.append((400.0, 0))

    t_env = T0 + (math.log(limiar / (a0 + amplitude)) - b0) / b1
    print(f"Q2: b0={b0:.8f}, b1={b1:.8f}, lambda={-b1:.8f}, meia-vida={math.log(2)/(-b1):.6f}")
    print(f"Fator inicial={math.exp(b0):.6f}, t_env={t_env:.8f}")
    print("Raiz | Iterações | Sentido")
    for raiz, i in raizes:
        print(f"{raiz:.12f} | {i} | {'descida' if derivada(raiz) < 0 else 'subida'}")
    descidas = [raiz for raiz, _ in raizes if derivada(raiz) < 0]
    print(f"Semanas inteiras abaixo de L: primeira={math.floor(descidas[0])+1}, "
          f"definitiva={math.floor(descidas[-1])+1}")
    if destino is None:
        return descidas[-1]

    print("Newton livre a partir de t0")
    x = float(T0)
    for i in range(1, 101):
        proximo = x - g(x) / derivada(x)
        if i <= 8:
            print(f"{i}: {proximo:.12f}")
        if i >= 8 and abs(proximo - x) <= 1e-10:
            break
        x = proximo
    print(f"Newton livre: x={proximo:.12f}, g(x)={g(proximo):.3g}")

    def px(u):
        return 70 + 750*(u-T0)/(400-T0)

    def py(v):
        return 295 - 225*(v + limiar)/(max(valores) + limiar)

    linha = " ".join(f"{px(u):.2f},{py(g(u)):.2f}" for u in np.linspace(T0, 400, 1321))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="375" viewBox="0 0 880 375">',
        '<rect width="880" height="375" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#172b45">',
        '<text x="70" y="35" font-size="21" font-weight="bold">IMO previsto em relação ao limiar</text>',
        f'<path d="M70 {py(0):.2f}H820" stroke="#b0472c" stroke-dasharray="5 4"/>',
        f'<polyline points="{linha}" fill="none" stroke="#236397" stroke-width="2"/>',
        '<path d="M70 62V300H820" fill="none" stroke="#526581"/>',
        f'<text x="63" y="{py(0)+5:.2f}" text-anchor="end">0</text>',
        '<text x="22" y="190" transform="rotate(-90 22 190)" text-anchor="middle">g(t) (ovos/armadilha)</text>',
        '<text x="445" y="357" text-anchor="middle">Semana</text>',
    ]
    for u in (70, 100, 150, 200, 250, 300, 350, 400):
        svg.append(f'<text x="{px(u):.2f}" y="323" text-anchor="middle">{u}</text>')
    for raiz, _ in raizes:
        svg.append(f'<circle cx="{px(raiz):.2f}" cy="{py(0):.2f}" r="4" fill="#b0472c"/>')
    destino.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")
    return descidas[-1]


def proporcao_corrigida(k, n):
    """Correção da Q3(b), definida também para k=0 e k=n."""
    return (k + 0.5) / (n + 1)


def questao_3(tg, n, k, destino, ultima_raiz):
    """Q3(c)-(d): linearizacao logit, ajuste da logistica e t95."""
    p = proporcao_corrigida(k, n)
    z = np.log(p / (1 - p))
    X = np.column_stack((np.ones_like(tg), tg))
    c0, c1 = gauss_pivoteamento(X.T @ X, X.T @ z)
    referencia = np.linalg.lstsq(X, z, rcond=None)[0]
    r = c1
    t50 = -c0 / c1
    t95 = t50 + math.log(19) / r
    S = np.sum((z - X @ np.array([c0, c1]))**2)
    print(f"Q3(c): c0={c0:.6f}, c1=r={r:.6f} /semana, t50={t50:.4f}, S_logit={S:.4f}")
    print(f"Maior diferenca em relacao a lstsq: {np.max(np.abs(np.array([c0, c1]) - referencia)):.3g}")
    print(f"Q3(d): t95 = t50 + ln(19)/r = {t95:.4f} semanas; ultima raiz Q2 = {ultima_raiz:.4f}; "
          f"t95 - raiz = {t95 - ultima_raiz:.4f}")

    def logistica(u):
        return 1 / (1 + np.exp(-r * (u - t50)))

    ex, ey, ew, eh = 85, 60, 785, 290
    xmin, xmax = 70, 160

    def px(u): return ex + ew * (u - xmin) / (xmax - xmin)
    def py(v): return ey + eh * (1 - v)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 450" width="910" height="450">',
        '<rect width="910" height="450" fill="white"/>',
        '<g font-family="Arial,sans-serif" font-size="14" fill="#172b45">',
        '<text x="85" y="31" font-size="21" font-weight="bold">Avanço do gene replacement</text>',
        '<text x="22" y="206" transform="rotate(-90 22 206)" text-anchor="middle">fração de ovos com o gene</text>',
        '<text x="477" y="396" text-anchor="middle">Semana</text>',
    ]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        svg.append(f'<path d="M{ex} {py(v):g}H{ex+ew}" stroke="#dce3eb"/>')
        svg.append(f'<text x="75" y="{py(v)+5:g}" text-anchor="end">{v:g}</text>')
    for u in range(70, 161, 10):
        svg.append(f'<text x="{px(u):.2f}" y="373" text-anchor="middle">{u}</text>')
    svg.append(f'<path d="M{ex} {py(0.95):g}H{ex+ew}" stroke="#b0472c" stroke-dasharray="5 4"/>')
    svg.append(f'<text x="{ex+ew-4}" y="{py(0.95)-6:g}" text-anchor="end" fill="#b0472c">95%</text>')
    svg.append(f'<path d="M{px(t95):.2f} {ey}V{ey+eh}" stroke="#b0472c" stroke-dasharray="3 4"/>')
    svg.append(f'<text x="{px(t95)+5:.2f}" y="{ey+14}" fill="#b0472c">t95 = {t95:.2f}</text>')
    svg.append(f'<path d="M{px(ultima_raiz):.2f} {ey}V{ey+eh}" stroke="#7c600a" stroke-dasharray="3 4"/>')
    svg.append(f'<text x="{px(ultima_raiz)-5:.2f}" y="{ey+14}" text-anchor="end" fill="#7c600a">última raiz = {ultima_raiz:.2f}</text>')
    linha = " ".join(f"{px(u):.2f},{py(logistica(u)):.2f}" for u in np.linspace(xmin, xmax, 400))
    svg.append(f'<polyline points="{linha}" fill="none" stroke="#172b45" stroke-width="2"/>')
    for u, v in zip(tg, k / n):
        svg.append(f'<circle cx="{px(u):.2f}" cy="{py(v):.2f}" r="3.5" fill="#236397"/>')
    svg.extend([
        '<text x="85" y="426" fill="#236397">● k/n observado</text>',
        '<text x="260" y="426">━ Logística ajustada</text>',
        '<text x="470" y="426" fill="#b0472c">┄ t95</text>',
        '<text x="560" y="426" fill="#7c600a">┄ última raiz de g (Q2)</text>',
        '</g></svg>',
    ])
    destino.write_text("\n".join(svg), encoding="utf-8")
    return r, t50, t95


def bonus_euler(r, t50):
    """Bonus: Euler para p' = r p (1-p) de t0 a t0+28, comparado com a logistica ajustada."""
    def logistica(u):
        return 1 / (1 + math.exp(-r * (u - t50)))

    inicial = logistica(T0)
    duracao = 28
    exata = logistica(T0 + duracao)
    print(f"Bonus: p(t0)={inicial:.8f}, exato em t0+28 = {exata:.8f}")
    print("h | passos | Euler | erro absoluto | ordem observada")
    erro_anterior = None
    resultados = []
    for h in (4, 2, 1):
        p = inicial
        passos = duracao // h
        for _ in range(passos):
            p += h * r * p * (1 - p)
        erro = abs(p - exata)
        ordem = "-" if erro_anterior is None else f"{math.log2(erro_anterior / erro):.4f}"
        print(f"{h} | {passos} | {p:.8f} | {erro:.8f} | {ordem}")
        erro_anterior = erro
        resultados.append((h, p, erro))
    return resultados


if __name__ == "__main__":
    pasta = Path(__file__).resolve().parent
    arquivo = pasta / "aedes_dados.csv"
    t, y, tg, n, k = le_dados(arquivo)
    print(f"{len(t)} semanas com IMO; {len(tg)} amostras geneticas")

    with arquivo.open() as f:
        semanas = np.array([int(linha["semana"]) for linha in csv.DictReader(f)])
    coef = questao_1(t, y, semanas, pasta / "parte3_q1_sazonalidade.svg")
    ultima_raiz = questao_2(t, y, coef, pasta / "parte3_q2_limiar.svg")
    print("Q3(b) | Semana | k | n | Proporção corrigida")
    for semana, positivos, total, proporcao in zip(tg, k, n, proporcao_corrigida(k, n)):
        print(f"        {semana:6.0f} {positivos:3.0f} {total:3.0f} {proporcao:10.4f}")
    r, t50, t95 = questao_3(tg, n, k, pasta / "parte3_q3_gene.svg", ultima_raiz)
    for limiar in (4, 6):
        print(f"Q4(a): L={limiar}")
        questao_2(t, y, coef, None, limiar=limiar)
    bonus_euler(r, t50)