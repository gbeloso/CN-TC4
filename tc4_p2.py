import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import pandas as pd

    return np, pd


@app.cell
def _(np):
    def hora_morte(k, T):
        tm = -(1/k) * np.log((37-18)/(T-18))
        hh = str(24 + tm).split('.')[0]
        mm = str(np.float64('0.' + str(24 + tm).split('.')[1]) * 60).split('.')[0]
        hora = hh + mm
        return hora

    return (hora_morte,)


@app.cell
def _(np):
    t = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]
    Ta = [18, 19.8, 21.2, 22.1, 22.8, 23.3, 23.6, 23.9, 24]
    # Caso de 30/10 (exercícios 2 e 3): parâmetros antes do arredondamento.
    k = (1/2) * (np.log((25.7-18)/(23.2-18)))
    TL = 18 + (25.7 - 18) * np.exp(k)
    L = 4
    return L, TL, Ta, k, t


@app.cell
def _():
    def euler(f, t0, y0, h, n):
        y, t = y0, t0
        for _ in range(n):
            y = y + h * f(t, y)
            t = t + h
        return y

    def rk4(f, t0, y0, h, n):
        y, t = y0, t0
        for _ in range(n):
            k1 = f(t, y)
            k2 = f(t + h/2, y + (h/2) * k1)
            k3 = f(t + h/2, y + (h/2) * k2)
            k4 = f(t + h, y + (h) * k3)
            y = y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
            t = t + h
        return y

    return euler, rk4


@app.cell
def _(L, Ta, euler, np, rk4, t):
    import marimo as mo

    ambiente = dict(zip(t, Ta))
    k_recurso = 0.196
    TL_recurso = 27.4

    def resfriamento(instante, temperatura):
        return -k_recurso * (temperatura - ambiente[instante])

    temp_euler = euler(resfriamento, L, TL_recurso, -0.5, round(L / 0.5))
    temp_rk4 = rk4(resfriamento, L, TL_recurso, -1, round(L))

    def minutos_antes_da_meia_noite(temperatura):
        return (60 / k_recurso) * np.log((37 - 18) / (temperatura - 18))

    def horario(minutos_antes):
        horas, minutos = divmod(round(24 * 60 - minutos_antes), 60)
        return f"{horas:02d}:{minutos:02d}"

    antes_euler = minutos_antes_da_meia_noite(temp_euler)
    antes_rk4 = minutos_antes_da_meia_noite(temp_rk4)
    diferenca = antes_euler - antes_rk4
    explicacao = mo.md(rf"""
    ## Parte 2 · Exercício 1

    A lei do resfriamento de Newton dá $T'(t)=-k[T(t)-T_a(t)]$.
    Usamos o laudo da versão A do Recurso (página 2):
    $k=0,196$ h⁻¹, $T(4)=27,4$ °C e a temperatura ambiente
    registrada a cada meia hora.

    Integramos de $t=4$ até $t=0$. Euler usa 8 passos de −0,5 h
    pela fórmula $T_{{i-1}}=T_i-0,5\,f(t_i,T_i)$.
    RK4 usa 4 passos de −1 h, com avaliações no início, no meio e
    no fim de cada passo. Esses instantes constam da tabela de $T_a$.

    Antes da meia-noite, o ambiente era de 18 °C. Se $\Delta t$ é o
    tempo entre o óbito e a meia-noite, então
    $T(0)=18+(37-18)e^{{-k\Delta t}}$. Portanto,
    $\Delta t=\frac{{1}}{{k}}\ln\frac{{37-18}}{{T(0)-18}}$.

    | Método | $T(0)$ | Minutos antes da meia-noite | Horário estimado |
    | --- | ---: | ---: | ---: |
    | Euler | {temp_euler:.4f} °C | {antes_euler:.2f} | {horario(antes_euler)} |
    | RK4 | {temp_rk4:.4f} °C | {antes_rk4:.2f} | {horario(antes_rk4)} |

    Os horários estão arredondados ao minuto. A diferença calculada antes
    do arredondamento é de **{diferenca:.2f} minutos**, com o RK4 mais tarde.
    No Recurso, **a culpada continua sendo a Múmia**. Os dois horários caem
    entre 22h25 e 23h00, quando ela dizia estar sozinha, refazendo as ataduras.
    O Vampiro, condenado no primeiro julgamento, aparece nas fotos do karaokê.
    """)
    print(f"1) Euler: T(0) = {temp_euler:.4f} °C, óbito às {horario(antes_euler)}")
    print(f"   RK4: T(0) = {temp_rk4:.4f} °C, óbito às {horario(antes_rk4)}")
    print(f"   Diferença: {diferenca:.2f} minutos")
    print("   Veredito do Recurso (versão A): a Múmia nos dois horários.")
    explicacao
    return


@app.cell
def _(L, TL, euler, k, np, pd):
    import marimo as _mo

    def f_2(t, T):
        return -k * (T - (18 + 3*t))

    def minutos_antes_2(T):
        return (60 / k) * np.log(19 / (T - 18))

    _temp_exata = 18 - 3/k + (TL - 18 - 3*L + 3/k) * np.exp(k*L)
    tempo_exato_2 = minutos_antes_2(_temp_exata)
    _linhas = []
    _erro_anterior = None
    for _h in (0.5, 0.25, 0.125):
        _n = round(L / _h)
        _temp = euler(f_2, L, TL, -_h, _n)
        _tempo = minutos_antes_2(_temp)
        _erro = abs(_temp - _temp_exata)
        _linhas.append({
            "h (h)": _h,
            "Passos": _n,
            "T(0) (°C)": _temp,
            "Erro em T(0) (°C)": _erro,
            "Erro atual / anterior": None if _erro_anterior is None else _erro / _erro_anterior,
            "Erro no horário (min)": abs(_tempo - tempo_exato_2),
        })
        _erro_anterior = _erro

    _tabela = pd.DataFrame(_linhas)
    print(f"2) T(0) exata = {_temp_exata:.6f} °C; óbito {tempo_exato_2:.4f} min antes da meia-noite")
    print(_tabela.to_string(index=False))
    _mo.vstack([
        _mo.md(rf"""
        ## Parte 2 · Exercício 2

        No caso de 30/10, $T_a(t)=18+3t$ entre a meia-noite e as 4h.
        A solução de $T'+kT=k(18+3t)$ com $T(4)=T_L$ é

        $$T(t)=18+3t-\frac{{3}}{{k}}+
        \left(T_L-30+\frac{{3}}{{k}}\right)e^{{-k(t-4)}}.$$

        Ela dá $T(0)={_temp_exata:.6f}$ °C e situa o óbito
        {tempo_exato_2:.4f} minutos antes da meia-noite.
        Euler parte de $T(4)$ e aplica $T_{{i-1}}=T_i-h f_2(t_i,T_i)$
        até chegar a $t=0$. A tabela compara cada resultado com a
        solução exata usando temperaturas e horários sem arredondamento.
        """),
        _tabela.round(6),
        _mo.md("Ao dividir o passo por dois, o erro em temperatura fica próximo "
               "da metade. Isso confirma o comportamento esperado do erro "
               "global de primeira ordem do método de Euler."),
    ])
    return f_2, minutos_antes_2, tempo_exato_2


@app.cell
def _(L, TL, euler, f_2, minutos_antes_2, rk4, tempo_exato_2):
    import marimo as _mo
    from itertools import count

    def _erro_euler(n):
        temperatura = euler(f_2, L, TL, -L / n, n)
        return abs(minutos_antes_2(temperatura) - tempo_exato_2)

    # Testa todos os números de passos em ordem para garantir o mínimo.
    _n = next(n for n in count(1) if _erro_euler(n) < 1)
    _erro = _erro_euler(_n)
    _anterior = _erro_euler(_n - 1)
    _n_rk4 = int(L)
    _temp_rk4 = rk4(f_2, L, TL, -1, _n_rk4)
    _erro_rk4 = abs(minutos_antes_2(_temp_rk4) - tempo_exato_2)

    _resumo = _mo.md(f"""
    ## Parte 2 · Exercício 3

    Para cada número de passos N, Euler parte de t = 4 e integra até
    t = 0 com passo −4/N. O erro é a diferença absoluta, em minutos,
    entre o horário estimado e o exato do Exercício 2, sem arredondar.

    Com {_n - 1} passos, o erro é {_anterior:.6f} min.
    Com {_n} passos (h = {L/_n:.6f} h), o erro cai para {_erro:.6f} min.
    Portanto, **{_n} é o menor número de passos** que atende ao limite.

    | Método | Passos | Avaliações da EDO | Erro no horário (min) |
    | --- | ---: | ---: | ---: |
    | Euler | {_n} | {_n} | {_erro:.6f} |
    | RK4 com h = 1 h | {_n_rk4} | {4*_n_rk4} | {_erro_rk4:.6f} |

    Euler faz uma avaliação da EDO por passo e RK4 faz quatro.
    Mesmo assim, Euler precisa de {_n/(4*_n_rk4):.2f} vezes o número
    de avaliações do RK4 para atender à tolerância.
    """)
    print(f"3) Euler: {_n} passos, erro {_erro:.6f} min; "
          f"com {_n - 1} passos, erro {_anterior:.6f} min.")
    print(f"   RK4: {_n_rk4} passos, {4*_n_rk4} avaliações, erro {_erro_rk4:.6f} min.")
    _resumo
    return


@app.cell
def _():
    import marimo as _mo

    _mo.md(r"""
    ## Parte 2 · Exercício 4

    Para a EDO $y'=f(t,y)$, um método explícito de Runge–Kutta
    de dois estágios tem a forma

    $$k_1=f(t_n,y_n),\qquad
    k_2=f(t_n+ch,y_n+ch k_1),\qquad
    y_{n+1}=y_n+h(b_1k_1+b_2k_2).$$

    O método do ponto médio usa a inclinação inicial $k_1$ para
    estimar $y$ no meio do intervalo. Em seguida, usa apenas a inclinação
    nesse ponto para avançar um passo completo:

    $$y_{n+1}=y_n+h f\!\left(t_n+\frac h2,\,
    y_n+\frac h2 f(t_n,y_n)\right).$$

    Comparando as fórmulas, temos $c=\frac12$, $b_1=0$ e $b_2=1$.
    Logo,

    $$b_1+b_2=0+1=1,\qquad b_2c=1\cdot\frac12=\frac12.$$

    Essas condições igualam os coeficientes de $h$ e $h^2$ aos da
    solução exata. De fato, expandindo $k_2$ em torno de $(t_n,y_n)$,
    a atualização numérica é

    $$y_{n+1}=y_n+h(b_1+b_2)f
    +h^2b_2c(f_t+f_yf)+O(h^3).$$

    Como $y''=f_t+f_yf$, a expansão da solução exata tem coeficientes
    $1$ e $\frac12$ nesses dois termos. Assim, para uma EDO
    suficientemente suave, o erro local é $O(h^3)$ e o erro global
    é $O(h^2)$.
    """)
    return


if __name__ == "__main__":
    app.run()
