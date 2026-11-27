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
    
    A_amp = np.hypot(a1, a2)  # Amplitude da componente sazonal

    # Desigualdade solicitada no enunciado
    print("Envoltória superior:")
    print("y_hat(t) <= (a0 + A) * exp(b0 + b1*(t - t0))")

    print("\nDemonstração da cota:")
    print(f"A = sqrt(a1² + a2²) = {A_amp:.6f}")
    print(f"a0 + A = {a0 + A_amp:.6f}")

    print("\nPortanto:")
    print(f"y_hat(t) <= {a0 + A_amp:.6f} * "
          f"exp({b0:.6f} + ({b1:.6f})*(t - {T0}))")

    t_env = T0 + (b0 + np.log((a0 + A_amp) / L)) / lam

    print("\nIsolando t na desigualdade:")
    print(f"t_env = {T0} + [ {b0:.6f} + "
          f"ln({(a0 + A_amp):.6f}/{L}) ] / {lam:.6f}")

    print(f"\nt_env = {t_env:.4f} semanas")
    print(f"Última raiz de g(t) = {max(raizes):.4f} semanas")

    print("Última raiz < t_env?",
          max(raizes) < t_env)

    # Verificação numérica da desigualdade
    tt_chk = np.linspace(T0, 400, 5000)
    cota = (a0 + A_amp) * env(tt_chk)

    print("\nVerificação numérica:")
    print("y_hat(t) <= cota em todo o intervalo?",
          bool(np.all(y_hat(tt_chk) <= cota + 1e-12)))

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
    
    print("Modelo logístico:")
    print("p(t) = 1 / (1 + exp(-r * (t - t50)))")

    print("\nAplicando a transformação logit:")
    print("ln(p / (1 - p)) = r * (t - t50)")

    print("\nDesenvolvendo:")
    print("ln(p / (1 - p)) = r*t - r*t50")

    print("\nComparando com a equação da reta:")
    print("c0 = -r*t50")
    print("c1 = r")

    print("\nPortanto:")
    print("ln(p / (1 - p)) = c0 + c1*t")

    print("----------------------------------------------------------------------------")

## B:
    print("Questão B")
    ph = (k + 0.5) / (n + 1)

    print(f"Total de amostras: {len(ph)}")
    print("\nSemana | n | k | Proporção corrigida")

    for semana, ni, ki, pi in zip(tg, n, k, ph):
        print(f"{semana:6.0f} | {ni:3.0f} | {ki:3.0f} | {pi:.4f}")
    
    print("Se fosse a proporção não fosse corrigida para sempre entre 0 e 1, teria problema em dois pontos: k = 0 e k = n")
    print("Se k fosse = igual a 0, então não teria nenhum gene nos ovos e tenderia a -inifito")
    print("Se k fosse igual a n, então considerariamos que todos os ovos tivessem o genes e tenderia ao +infinito")
    print("----------------------------------------------------------------------------")
        
## C:
    print("Questão C")
    ph = (k + 0.5) / (n + 1)

    w = np.log(ph / (1 - ph))

    # Ajuste da reta: w = c0 + c1*t
    Xl = np.column_stack([np.ones_like(tg), tg])
    cl = gauss_pivoteamento(Xl.T @ Xl, Xl.T @ w)

    c0, c1 = cl

    # Recuperação dos parâmetros do modelo logístico
    r = c1
    t50 = -c0 / c1

    print(f"Equação ajustada: logit(p) = {c0:.6f} + {c1:.6f}t")
    print(f"Taxa de crescimento (r): {r:.6f} por semana")
    print(f"Semana em que p = 50% (t50): {t50:.2f}")

    # Comparação com o ajuste por mínimos quadrados do NumPy
    cl_numpy = np.linalg.lstsq(Xl, w, rcond=None)[0]
    print("Diferença em relação ao NumPy:",
        np.max(np.abs(cl - cl_numpy)))

    # Curva logística ajustada
    tf = np.linspace(min(tg), max(tg) + 10, 500)
    p_logistica = 1 / (1 + np.exp(-r * (tf - t50)))

    # Gráfico dos dados e do modelo ajustado
    plt.figure(figsize=(8, 5))
    plt.scatter(tg, ph, label="Proporções corrigidas", zorder=3)
    plt.plot(tf, p_logistica, label="Modelo logístico ajustado")
    plt.xlabel("Semana")
    plt.ylabel("Fração de ovos com o gene")
    plt.title("Ajuste do modelo logístico 3c")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    print("----------------------------------------------------------------------------")    

## D:
    print("Questão D")
   # 1. Cálculo do instante em que p(t) = 0.95
    t95 = t50 + np.log(19) / r
    semana95 = int(np.ceil(t95))

    print(f"t95 = {t95:.4f} semanas")
    print(f"O gene atinge 95% na semana {semana95}")

    # 2. Última raiz da Questão 2
    ultima_raiz = max(raizes)
    semana_permanente = int(np.floor(ultima_raiz)) + 1

    print(f"Última raiz da Questão 2 = {ultima_raiz:.4f}")
    print(f"IMO fica abaixo do limiar permanentemente a partir da semana {semana_permanente}")

    # 3. Comparação dos dois acontecimentos
    diferenca = t95 - ultima_raiz

    print(f"Diferença entre os eventos: {diferenca:.2f} semanas")

    if t95 < ultima_raiz:
        print("O gene atinge 95% antes da supressão permanente do IMO.")
    elif t95 > ultima_raiz:
        print("A supressão permanente do IMO ocorre antes de o gene atingir 95%.")
    else:
        print("Os dois eventos ocorrem praticamente ao mesmo tempo.")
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

## B:
    print("Questão B")
    print("O gene chega a 95% antes.")
    print ("Em ambos os casos, artigo e atividade, o processo é governado pela velocidade de substituição genética.")
    print("No artigo, combinar SIT e replacement quase não altera o tempo total em relação ao replacement sozinho")
    print("Na atividade, a defasagem já acontece na semana 52, atingindo os 95% na semana 125. A redução definitiva só acontece, ")
    print(" estando abaixo de L, na semana 177")
    print("----------------------------------------------------------------------------")

## C:
    print("Questão C")
    print("Tudo após a semana 156 é extrapolação, sendo elas a última raíz g(t), supressão abaixo de L para sempre e tevn ")
    print ("(utiliado para mostrar que não haverá mais raízes). O modelo não interpreta se terá alterações biológicas ou climáticas, ")
    print("que podem alterar a dinâmica populacional.")
    print("O artigo usado de referência utiliza 17 EDOs que representam as interações e processos responsáveis por essa dinâmica")
    print("----------------------------------------------------------------------------")

# Questão bônus
    print("Questão bônus")
    rr = r;_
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