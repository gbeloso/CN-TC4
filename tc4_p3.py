"""
Resumo dos resultados obtidos (tc4_p3.py)
(4 algarismos significativos; semanas com 2 casas decimais)

+---------+------------------------------------------+-----------------------------------------------------------+
| Questão | Parâmetros / Métricas                    | Valores                                                   |
+---------+------------------------------------------+-----------------------------------------------------------+
| Q1      | a0, a1, a2, S                            | a0 = 45.99 | a1 = 20.87 | a2 = 25.65 | S = 3261           |
|         | A, t_pico                                | A = 33.07 | t_pico = 7.35 sem                             |
+---------+------------------------------------------+-----------------------------------------------------------+
| Q2      | b0, lambda, meia-vida                    | b0 = 0.04254 | lambda = 0.02088 /sem | t_1/2 = 33.20 sem |
|         | raízes de g (L = 5.0)                    | 132.80, 143.76, 176.72                                    |
|         | 1ª semana | "para sempre" | t_env        | 1ª = 133 | para sempre = 177 | t_env = 204.26             |
+---------+------------------------------------------+-----------------------------------------------------------+
| Q3      | r, t50, t95 (3A: logit linear)           | r = 0.1206 /sem | t50 = 99.94 sem | t95 = 124.35 sem      |
|         | r, t95 (3B: regressão logística IRLS)    | r = 0.1198 /sem | t95 = 123.83 sem                        |
+---------+------------------------------------------+-----------------------------------------------------------+
| Q4      | "para sempre" com L = 4 e L = 6          | L = 4: semana 215 | L = 6: semana 175                     |
+---------+------------------------------------------+-----------------------------------------------------------+
| Bônus   | erros de Euler para h = 4, 2, 1          | Erro 4 =  0.3246 | Erro 2 = 0.3784 | Erro 1 = 0.4090      |
+---------+------------------------------------------+-----------------------------------------------------------+
"""
import csv
import math
import numpy as np
import matplotlib.pyplot as plt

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
    """Eliminacao de Gauss com pivotamento parcial + substituicao regressiva."""
    A = np.array(A, dtype=float).copy()
    b = np.array(b, dtype=float).copy()
    n = len(b)

    # Eliminação
    for j in range(n - 1):
        # pivotamento parcial: linha com maior |valor| na coluna j (de j para baixo)
        p = j + np.argmax(np.abs(A[j:, j]))
        if A[p, j] == 0:
            raise ValueError("Matriz singular")
        if p != j:
            A[[j, p]] = A[[p, j]]
            b[[j, p]] = b[[p, j]]
        # zera abaixo do pivô
        for i in range(j + 1, n):
            m = A[i, j] / A[j, j]
            A[i, j:] -= m * A[j, j:]
            b[i] -= m * b[j]

    if A[n - 1, n - 1] == 0:
        raise ValueError("Matriz singular")

    # Substituição regressiva
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


if __name__ == "__main__":

    t, y, tg, n, k = le_dados("aedes_dados.csv")
    print(f"{len(t)} semanas com IMO; {len(tg)} amostras geneticas")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(t, y, ".", ms=4)
    ax1.axvline(T0, ls="--", c="gray")
    ax1.set_ylabel("IMO (ovos/armadilha)")
    ax2.plot(tg, k / n, "o")
    ax2.set_ylabel("fração com o gene")
    ax2.set_xlabel("semana")
    plt.tight_layout(); plt.show()

    # filtrar dados
# Questao 1:
    print("Questão 1")
## A:
    print("Questão A")
    mask = t < T0
    tt, yy = t[mask], y[mask]
    print(f"Semanas com IMO antes da soltura: {len(tt)}")

    X = np.column_stack([np.ones_like(tt), np.cos(OMEGA * tt), np.sin(OMEGA * tt)])
    XtX = X.T @ X
    Xty = X.T @ yy

    a = gauss_pivoteamento(XtX, Xty)
    a_np = np.linalg.lstsq(X, yy, rcond=None)[0]

    print("a (Gauss):", a)
    print("a (numpy):", a_np)
    print("Maior diferença:", np.max(np.abs(a - a_np)))
    print("----------------------------------------------------------------------------")
## B:
    print("Questão B") 
    a0, a1, a2 = a
    r = yy - X @ a
    S = np.sum(r**2)

    print(f"a0 = {a0:.6f}")
    print(f"a1 = {a1:.6f}")
    print(f"a2 = {a2:.6f}")
    print(f"S  = {S:.6f}")
    print("----------------------------------------------------------------------------")


    ## C:
    print("Questão C")
    A_amp = np.hypot(a1, a2)
    phi = math.atan2(a2, a1)       
    t_pico = (phi / OMEGA) % 52       # reduz para [0, 52)

    print(f"Amplitude A = {A_amp:.6f}")
    print(f"t_pico = {t_pico:.3f} (semana do ano)")
    print("Em fevereiro, durante o verão, que se estende da semana 52 a 11")

    # verificacao: a forma amplitude-fase deve reproduzir o ajuste
    s_fase = a0 + A_amp * np.cos(OMEGA * (tt - t_pico))
    print("Max |diferenca| entre as formas:", np.max(np.abs(s_fase - X @ a)))
    print("----------------------------------------------------------------------------")

# D:
    def s_hat(x):
        return a0 + a1 * np.cos(OMEGA * x) + a2 * np.sin(OMEGA * x)

    tf = np.linspace(t.min(), t.max(), 2000)
    antes = tf <= T0
    depois = tf >= T0

    plt.figure(figsize=(10, 5))
    plt.plot(t, y, ".", ms=4, c="tab:blue", label="IMO observado")
    plt.plot(tf[antes], s_hat(tf[antes]), "-", c="tab:red", lw=2,
             label="ajuste (t < t0)")
    plt.plot(tf[depois], s_hat(tf[depois]), "--", c="tab:red", lw=2,
             label="esperado sem controle (t ≥ t0)")
    plt.axvline(T0, ls=":", c="gray", label="início da soltura (t0)")
    plt.xlabel("semana")
    plt.ylabel("IMO (ovos/armadilha)")
    plt.title("Ajuste sazonal do IMO (1d)")
    plt.legend()
    plt.tight_layout()
    plt.show()

# Questão 2
    print("Questão 2")
## A:
    print("Questão A")
    mask2 = t >= T0
    t2, y2 = t[mask2], y[mask2]

    z = np.log(y2 / s_hat(t2))
    X2 = np.column_stack([np.ones_like(t2), t2 - T0])

    b = gauss_pivoteamento(X2.T @ X2, X2.T @ z)

    b0, b1 = b
    lam = -b1
    meia_vida = np.log(2) / lam
    print(f"b0 = {b0:.6f}")
    print(f"b1 = {b1:.6f}")
    print(f"lambda = {lam:.6f} por semana")
    print(f"meia-vida = {meia_vida:.2f} semanas")
    
    print("bo muito diferente de 0 significa um salto imediato em t0, ou que o ajuste está errado perto de 0")
    print("----------------------------------------------------------------------------")

    ## B:
    def env(x):
        return np.exp(b0 + b1 * (x - T0))

    def s_der(x):
        return OMEGA * (-a1 * np.sin(OMEGA * x) + a2 * np.cos(OMEGA * x))

    def y_hat(x):
        return s_hat(x) * env(x)

    def g(x):
        return y_hat(x) - L

    def g_der(x):
        return env(x) * (s_der(x) + b1 * s_hat(x))

## C:
    print("Questão C")
    def newton(f, df, x0, tol=1e-10, itmax=50):
        """Devolve (raiz, n_iteracoes, historico)."""
        x = x0
        hist = [x]
        for it in range(1, itmax + 1):
            d = df(x)
            if d == 0:
                raise ZeroDivisionError("derivada nula")
            passo = f(x) / d
            x = x - passo
            hist.append(x)
            if abs(passo) < tol:
                return x, it, hist
        raise RuntimeError("Newton nao convergiu")

    # 1) tabela de g nas semanas inteiras
    semanas = np.arange(T0, 401)
    gs = g(semanas)

    # 2) trocas de sinal (e zeros exatos, se houver)
    idx = np.where(gs[:-1] * gs[1:] < 0)[0]
    print("Trocas de sinal nos intervalos [k, k+1]:", [(int(semanas[i]), int(semanas[i]) + 1) for i in idx])

    # 3) Newton em cada intervalo, partindo do ponto medio
    raizes = []
    print(f"{'intervalo':>12} {'raiz':>16} {'iter':>5} {'g(raiz)':>12}")
    for i in idx:
        a_, b_ = semanas[i], semanas[i] + 1
        r, nit, _ = newton(g, g_der, (a_ + b_) / 2)
        raizes.append(r)
        print(f"[{a_:4d},{b_:4d}] {r:16.10f} {nit:5d} {g(r):12.2e}")
    print("----------------------------------------------------------------------------")
   
## Questão D
    print("Questão D")
    
    # semanas inteiras
    abaixo = semanas[gs < 0]
    print("Primeira semana inteira com y_hat < L:", int(abaixo[0]))

    # a partir de qual semana fica abaixo para sempre (ate 400)
    acima = semanas[gs >= 0]
    sempre_abaixo = int(acima[-1]) + 1
    print("Abaixo de L para sempre a partir da semana:", sempre_abaixo)
    print("----------------------------------------------------------------------------")
  
## Questão E
    print("Questão E")
    A_amp = np.hypot(a1, a2)           # amplitude da Questao 1(c)
    t_env = T0 + (b0 + np.log((a0 + A_amp) / L)) / lam
    print(f"a0 + A = {a0 + A_amp:.6f}")
    print(f"t_env = {t_env:.4f}")
    print(f"ultima raiz = {max(raizes):.4f}")
    print(f"t_env <= 400? {t_env <= 400}")

    # conferencia numerica da cota
    tt_chk = np.linspace(T0, 400, 5000)
    cota = (a0 + A_amp) * env(tt_chk)
    print("y_hat <= cota em todo o intervalo?", bool(np.all(y_hat(tt_chk) <= cota + 1e-12)))
    print("----------------------------------------------------------------------------")

## Questão F
    print("Questão F")
    print(f"g(t0) = {g(float(T0)):.6f},  g'(t0) = {g_der(float(T0)):.6e}")

    # Newton sem limite de convergencia: guardamos o historico mesmo se falhar
    x = float(T0)
    hist = [x]
    for it in range(1, 51):
        d = g_der(x)
        if d == 0:
            print("derivada nula, parou")
            break
        passo = g(x) / d
        x = x - passo
        hist.append(x)
        if abs(passo) < 1e-10:
            break

    print(f"{'iter':>4} {'x':>16} {'g(x)':>14} {'g(x)':>0}")
    for i, xi in enumerate(hist[:9]):      # x0 + 8 iteracoes
        print(f"{i:4d} {xi:16.6f} {g(xi):14.6e}")

    print(f"\nTotal de iteracoes: {len(hist) - 1}")
    print(f"Ponto final: x = {hist[-1]:.6f},  g = {g(hist[-1]):.3e}")
    print(f"Raiz mais proxima (da tabela): {min(raizes, key=lambda r: abs(r - hist[-1])):.6f}")
    print("Previsão de cruzar L em 132,803")
    print("----------------------------------------------------------------------------")
    
# Questão 3
    print("Questão 3")

## A
    print("Questão A")
    # Questão 3A - ajuste linearizado do modelo logístico

    # Correção da proporção para evitar logit infinito
    ph = (k + 0.5) / (n + 1)

    print(f"Quantidade de amostras utilizadas: {len(ph)}")

    # Transformação logit
    w = np.log(ph / (1 - ph))

    # Matriz do ajuste linearizado
    Xl = np.column_stack([np.ones_like(tg), tg])

    # Equações normais e eliminação de Gauss
    cl = gauss_pivoteamento(Xl.T @ Xl, Xl.T @ w)

    # Parâmetros da logística
    r_ = cl[1]
    t50 = -cl[0] / r_

    # Tempo para atingir 95%
    t95_lin = t50 + np.log(19) / r_

    print(f"r = {r_:.6f} por semana")
    print(f"t50 = {t50:.2f} semanas")
    print(f"t95 = {t95_lin:.2f} semanas")
    
    c0, c1 = cl

    print(f"Equação ajustada: logit(p) = {c0:.6f} + ({c1:.6f}) * t")
    print(f"Coeficiente angular (r): {c1:.6f}")
    print(f"Coeficiente linear (c0): {c0:.6f}")
    
        # Gráfico da transformação logit e da reta ajustada
    plt.figure(figsize=(9, 5))

    plt.scatter(tg, w, label="Dados transformados (logit)", color="blue")

    t_linha = np.linspace(min(tg), max(tg), 200)
    w_linha = c0 + c1 * t_linha

    plt.plot(t_linha, w_linha, label="Reta ajustada", color="red")

    plt.xlabel("Semana")
    plt.ylabel("logit(p)")
    plt.title("Linearização do modelo logístico (3a)")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("----------------------------------------------------------------------------")

## B:
    print("Questão B")
    print("amostras geneticas: semanas", tg.min(), "a", tg.max(), "| antes de t0:", int(np.sum(tg < T0)))

    Xg = np.column_stack([np.ones_like(tg), tg - T0])
    c = np.zeros(2)
    for it in range(1, 51):
        p = 1 / (1 + np.exp(-(Xg @ c)))
        grad = Xg.T @ (k - n * p)
        H = Xg.T @ ((n * p * (1 - p))[:, None] * Xg)
        delta = gauss_pivoteamento(H, grad)
        c = c + delta
        if np.max(np.abs(delta)) < 1e-10:
            break
    c0, c1 = c
    print(f"IRLS: {it} iteracoes | c0 = {c0:.6f}, c1 = {c1:.6f}")

    # tempo para 95%
    t95 = T0 + (np.log(19) - c0) / c1
    print(f"t95 = {t95:.2f}")

    # qualidade do ajuste e incerteza
    p_hat = 1 / (1 + np.exp(-(Xg @ c)))
    cov = np.linalg.inv(Xg.T @ ((n * p_hat * (1 - p_hat))[:, None] * Xg))
    print("erro-padrao de c0, c1:", np.sqrt(np.diag(cov)))
    print("fracao prevista em t = 156:", 1 / (1 + np.exp(-(c0 + c1 * (156 - T0)))))

    # grafico de conferencia
    tf2 = np.linspace(T0, max(t95, tg.max()) + 20, 500)
    plt.figure(figsize=(8, 4))
    plt.plot(tg, k / n, "o", label="dados")
    plt.plot(tf2, 1 / (1 + np.exp(-(c0 + c1 * (tf2 - T0)))), "-", label="logistica")
    plt.axhline(0.95, ls=":", c="gray")
    plt.xlabel("semana"); plt.ylabel("fração com o gene"); plt.legend()
    plt.title("3(B)")
    plt.tight_layout(); plt.show()
    print("----------------------------------------------------------------------------")

## C:
    print("Questão C")
    # Questao 3 (c): incerteza de lambda e propagacao para a raiz "para sempre"
    m2 = len(t2)
    res2 = z - X2 @ b
    sigma2 = np.sqrt(np.sum(res2**2) / (m2 - 2))
    cov_b = sigma2**2 * np.linalg.inv(X2.T @ X2)
    ep_b0, ep_b1 = np.sqrt(np.diag(cov_b))
    print(f"b0 = {b0:.4f} +- {ep_b0:.4f} | lambda = {lam:.5f} +- {ep_b1:.5f}")

    # refaz a ultima raiz (L = 5) com lambda no extremo inferior e superior
    def ultima_raiz(b0_, b1_, Lv=5.0):
        yh = lambda x: s_hat(x) * np.exp(b0_ + b1_ * (x - T0)) - Lv
        dyh = lambda x: np.exp(b0_ + b1_ * (x - T0)) * (s_der(x) + b1_ * s_hat(x))
        sem = np.arange(T0, 700)
        gs_ = yh(sem.astype(float))
        idx_ = np.where(gs_[:-1] * gs_[1:] < 0)[0]
        if len(idx_) == 0:
            return None
        r, _, _ = newton(yh, dyh, sem[idx_[-1]] + 0.5)
        return r

    for rotulo, b1_ in (("lambda - 2ep", b1 + 2 * ep_b1),
                        ("lambda      ", b1),
                        ("lambda + 2ep", b1 - 2 * ep_b1)):
        print(f"{rotulo}: ultima raiz = {ultima_raiz(b0, b1_)}")

    # ajuste vs dados em t0..156 (validacao do modelo)
    print("RMS de IMO - y_hat em t0..156:", np.sqrt(np.mean((y2 - y_hat(t2))**2)))
    print("----------------------------------------------------------------------------")    

## D:
    print("Questão D")
    # Questao 3 (d)
    t95 = T0 + (np.log(19) - c0) / c1
    semana95 = int(np.ceil(t95))

    # conferencia: raiz de p(t) - 0.95 por Newton (p' = c1 p (1 - p))
    pf  = lambda x: 1 / (1 + np.exp(-(c0 + c1 * (x - T0))))
    fp  = lambda x: pf(x) - 0.95
    dfp = lambda x: c1 * pf(x) * (1 - pf(x))
    r95, nit, _ = newton(fp, dfp, t95 - 5)     # chute perto, para convergir
    print(f"t95 (forma fechada) = {t95:.4f}  -> semana {semana95}")
    print(f"t95 (Newton)        = {r95:.4f}  ({nit} iteracoes)")

    # comparacao com a ultima raiz da Questao 2 (L = 5)
    ult = max(raizes)
    print(f"ultima raiz (Q2)    = {ult:.4f}  -> 'abaixo para sempre' na semana {int(np.floor(ult)) + 1}")
    print(f"diferenca t95 - ultima raiz = {t95 - ult:+.2f} semanas")
    print("Acontece primeiro:", "gene a 95%" if t95 < ult else "IMO abaixo de L para sempre")

    # incerteza de t95 (metodo delta) e posicao em relacao aos dados
    g_t = np.array([-1 / c1, -(np.log(19) - c0) / c1**2])   # d t95 / d(c0, c1)
    ep_t95 = np.sqrt(g_t @ cov @ g_t)
    print(f"t95 = {t95:.1f} +- {ep_t95:.1f} semanas | extrapolacao? {t95 > 156}")
    print("----------------------------------------------------------------------------")


# Questão 4
    print("Questão 4")
## Questão A
    print("Questão A") 
    
    def analisa_limiar(Lv):
        """Calcula raizes, semanas de controle e cota t_env para o limiar Lv."""
        gL = lambda x: y_hat(x) - Lv
        sem = np.arange(T0, 401)
        gs_ = gL(sem.astype(float))
        idx_ = np.where(gs_[:-1] * gs_[1:] < 0)[0]
        rs = [newton(gL, g_der, sem[i] + 0.5)[0] for i in idx_]
        abaixo_ = sem[gs_ < 0]
        acima_ = sem[gs_ >= 0]
        primeira = int(abaixo_[0]) if len(abaixo_) else None
        sempre = int(acima_[-1]) + 1 if len(acima_) else int(T0)
        t_env_ = T0 + (b0 + np.log((a0 + A_amp) / Lv)) / lam
        return Lv, rs, primeira, sempre, t_env_

    linhas = [analisa_limiar(Lv) for Lv in (4.0, 5.0, 6.0)]  # 5 serve de controle: deve repetir a 2(d)
    raizes_strs = [", ".join(f"{r:.4f}" for r in rs) for _, rs, _, _, _ in linhas]
    w_r = max(len("raízes"), max(len(s) for s in raizes_strs))

    print(f"{'L':>4}  {'raízes':<{w_r}}  {'1ª semana abaixo':>16}  {'abaixo para sempre':>18}  {'t_env':>8}")
    print("-" * (w_r + 54))
    for (Lv, _, primeira, sempre, t_env_), r_str in zip(linhas, raizes_strs):
        p_str = str(primeira) if primeira is not None else "-"
        print(f"{Lv:4.1f}  {r_str:<{w_r}}  {p_str:>16}  {sempre:>18}  {t_env_:8.2f}")
    
    print("É sensível ao limiar apenas quando fica abaixo de 5")
    print("----------------------------------------------------------------------------")
    
# Questão bônus
    print("Questão bônus")
    rr = r_
    p_ex = lambda x: 1 / (1 + np.exp(-rr * (x - t50)))
    p0 = p_ex(T0)
    tf_ = T0 + 28

    def euler_log(h):
        N = int(round(28 / h))
        q = p0
        for _ in range(N):
            q = q + h * rr * q * (1 - q)
        return q

    print(f"p(t0) = {p0:.6f} | exato em t0+28 = {p_ex(tf_):.6f}")
    erros = []
    print(f"{'h':>3} {'Euler':>10} {'|erro|':>12}")
    for h in (4, 2, 1):
        q = euler_log(h)
        erros.append(abs(q - p_ex(tf_)))
        print(f"{h:3d} {q:10.6f} {erros[-1]:12.3e}")
    for i in range(2):
        print(f"razao {erros[i]/erros[i+1]:.3f} -> ordem {np.log2(erros[i]/erros[i+1]):.3f}")