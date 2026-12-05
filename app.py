import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fractions import Fraction
import copy

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Suite Optimización I — Gimnasios 1 al 5",
    page_icon="🏆",
    layout="wide"
)

st.title("🏆 Suite Integral de Optimización I (Gimnasios 1 al 5)")
st.caption("UNAM · FES Acatlán · Matemáticas Aplicadas y Computación — Notación y algoritmos exactos")

# ==============================================================================
# UTILIDADES EXACTAS (FRACCIONES, LATEX Y ÁLGEBRA MATRICIAL)
# ==============================================================================
def to_frac(val):
    if isinstance(val, Fraction):
        return val
    return Fraction(str(val)).limit_denominator(10**6)

def fmt_frac(val):
    f = to_frac(val)
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"

def fmt_latex_frac(val):
    f = to_frac(val)
    if f.denominator == 1:
        return str(f.numerator)
    if f.numerator < 0:
        return rf"-\frac{{{abs(f.numerator)}}}{{{f.denominator}}}"
    return rf"\frac{{{f.numerator}}}{{{f.denominator}}}"

def fmt_m_expr(m_coef, const_coef):
    """Formatea expresiones a*M + b exactamente como en Gym 3 (pág. 31)."""
    m_c = to_frac(m_coef)
    b_c = to_frac(const_coef)
    if m_c == 0:
        return fmt_frac(b_c)
    if m_c == 1:
        m_str = "M"
    elif m_c == -1:
        m_str = "-M"
    else:
        m_str = f"{fmt_frac(m_c)}M"
    if b_c == 0:
        return m_str
    elif b_c > 0:
        return f"{m_str} + {fmt_frac(b_c)}"
    else:
        return f"{m_str} - {fmt_frac(abs(b_c))}"

def mat_to_latex(M):
    rows = [" & ".join(fmt_latex_frac(x) for x in r) for r in M]
    return r"\begin{pmatrix} " + r" \\ ".join(rows) + r" \end{pmatrix}"

def vec_col_to_latex(v):
    return r"\begin{pmatrix} " + r" \\ ".join(fmt_latex_frac(x) for x in v) + r" \end{pmatrix}"

def vec_row_to_latex(v):
    return r"\begin{pmatrix} " + " & ".join(fmt_latex_frac(x) for x in v) + r" \end{pmatrix}"

def str_vec_col_to_latex(names):
    return r"\begin{pmatrix} " + r" \\ ".join(names) + r" \end{pmatrix}"

def mat_mul(A, B):
    m, k = len(A), len(A[0])
    n = len(B[0])
    res = [[Fraction(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            res[i][j] = sum(A[i][p] * B[p][j] for p in range(k))
    return res

def mat_vec_mul(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]

def vec_mat_mul(v, A):
    return [sum(v[i] * A[i][j] for i in range(len(v))) for j in range(len(A[0]))]

# ==============================================================================
# PREPROCESAMIENTO UNIVERSAL DEL MODELO (EQUIVALENCIAS 1 A 5 DE GYM 3)
# ==============================================================================
def preparar_modelo_universal(obj_type, c_orig, A_orig, signos_orig, b_orig, var_signs):
    """
    Convierte cualquier modelo (Max/Min, <=/>=/=, b_i < 0, variables NR o <= 0)
    a Forma Estándar y Forma Ampliada siguiendo Gym 3 (págs. 6-9, 26-28).
    """
    m = len(A_orig)
    n_orig = len(c_orig)

    var_names = []
    c_std = []
    A_cols = []
    var_map = []

    for j in range(n_orig):
        s_var = var_signs[j]
        col_j = [to_frac(A_orig[i][j]) for i in range(m)]
        cj = to_frac(c_orig[j])

        if s_var == ">= 0":
            idx = len(var_names) + 1
            var_names.append(f"x_{idx}")
            c_std.append(cj)
            A_cols.append(col_j)
            var_map.append((j, "+1", idx - 1))
        elif s_var == "<= 0":
            idx = len(var_names) + 1
            var_names.append(f"x_{idx}")
            c_std.append(-cj)
            A_cols.append([-val for val in col_j])
            var_map.append((j, "-1", idx - 1))
        else:  # Equivalencia 5: variable no restringida x_j = x_a - x_b
            idx1 = len(var_names) + 1
            idx2 = idx1 + 1
            var_names.extend([f"x_{idx1}", f"x_{idx2}"])
            c_std.extend([cj, -cj])
            A_cols.append(col_j)
            A_cols.append([-val for val in col_j])
            var_map.append((j, "NR", idx1 - 1, idx2 - 1))

    A_std = [[A_cols[j][i] for j in range(len(var_names))] for i in range(m)]
    b_std = [to_frac(b_orig[i]) for i in range(m)]
    signos_std = list(signos_orig)
    flipped_rows = [False] * m

    # Asegurar b_i >= 0 (Equivalencia 2b)
    for i in range(m):
        if b_std[i] < 0:
            flipped_rows[i] = True
            b_std[i] = -b_std[i]
            A_std[i] = [-val for val in A_std[i]]
            if signos_std[i] == "<=":
                signos_std[i] = ">="
            elif signos_std[i] == ">=":
                signos_std[i] = "<="

    num_x_dec = len(var_names)
    slack_excess_info = []

    for i in range(m):
        if signos_std[i] == "<=":
            idx = len(var_names) + 1
            name = f"x_{idx}"
            var_names.append(name)
            c_std.append(Fraction(0))
            for r in range(m):
                A_std[r].append(Fraction(1) if r == i else Fraction(0))
            slack_excess_info.append(("holgura", i, len(var_names) - 1, name))
        elif signos_std[i] == ">=":
            idx = len(var_names) + 1
            name = f"x_{idx}"
            var_names.append(name)
            c_std.append(Fraction(0))
            for r in range(m):
                A_std[r].append(Fraction(-1) if r == i else Fraction(0))
            slack_excess_info.append(("exceso", i, len(var_names) - 1, name))
        else:
            slack_excess_info.append(("igualdad", i, None, None))

    A_amp = [list(row) for row in A_std]
    all_names_amp = list(var_names)
    art_indices = []
    art_names = []
    base_indices = []

    art_count = 0
    for i in range(m):
        info = slack_excess_info[i]
        if info[0] == "holgura":
            base_indices.append(info[2])
        else:
            art_count += 1
            a_name = f"a_{art_count}"
            all_names_amp.append(a_name)
            for r in range(m):
                A_amp[r].append(Fraction(1) if r == i else Fraction(0))
            col_a = len(all_names_amp) - 1
            art_indices.append(col_a)
            art_names.append(a_name)
            base_indices.append(col_a)

    return {
        "m": m,
        "n_orig": n_orig,
        "is_max": (obj_type == "Maximizar"),
        "var_names": var_names,
        "all_names_amp": all_names_amp,
        "num_x_dec": num_x_dec,
        "c_std": c_std,
        "A_std": A_std,
        "A_amp": A_amp,
        "b_std": b_std,
        "signos_std": signos_std,
        "flipped_rows": flipped_rows,
        "art_indices": art_indices,
        "art_names": art_names,
        "base_indices": base_indices,
        "var_map": var_map,
        "necesita_artificiales": len(art_indices) > 0
    }

# ==============================================================================
# MOTOR 1: SIMPLEX REVISADO (ESTÁNDAR, DOS FASES REVISADO Y M GRANDE REVISADO)
# ==============================================================================
def resolver_simplex_revisado(prep, variante="Dos Fases Revisado"):
    m = prep["m"]
    is_max = prep["is_max"]
    b_std = prep["b_std"]
    var_names = prep["var_names"]
    all_names_amp = prep["all_names_amp"]
    art_indices = prep["art_indices"]
    base_indices = list(prep["base_indices"])
    A_std = prep["A_std"]
    A_amp = prep["A_amp"]
    c_std = prep["c_std"]

    B_inv = [[Fraction(1) if r == c else Fraction(0) for c in range(m)] for r in range(m)]
    historial = []

    def correr_fase_rev(fase_num, is_max_fase, c_vec, A_mat, names_list, base_idx, B_inv_curr):
        for it in range(1, 70):
            total_cols = len(names_list)
            nb_idx = [j for j in range(total_cols) if j not in base_idx]

            c_B = [c_vec[i] for i in base_idx]
            x_B = mat_vec_mul(B_inv_curr, b_std)
            z_val = sum(c_B[i] * x_B[i] for i in range(m))

            cB_Binv = vec_mat_mul(c_B, B_inv_curr)
            zj_cj_nb = []
            for j in nb_idx:
                col_a = [A_mat[r][j] for r in range(m)]
                zj = sum(cB_Binv[r] * col_a[r] for r in range(m))
                zj_cj_nb.append(zj - c_vec[j])

            cand_entrada = []
            for k, j in enumerate(nb_idx):
                val = zj_cj_nb[k]
                if is_max_fase and val < 0:
                    cand_entrada.append((j, val))
                elif (not is_max_fase) and val > 0:
                    cand_entrada.append((j, val))

            step_info = {
                "fase": fase_num,
                "iter": it,
                "is_max": is_max_fase,
                "base_names": [names_list[i] for i in base_idx],
                "nb_names": [names_list[j] for j in nb_idx],
                "c_B": list(c_B),
                "B_inv": [list(r) for r in B_inv_curr],
                "x_B": list(x_B),
                "z_val": z_val,
                "zj_cj_nb": list(zj_cj_nb),
                "status": "iterando"
            }

            if not cand_entrada:
                step_info["status"] = "optimo_fase"
                historial.append(step_info)
                return "optimo", base_idx, B_inv_curr, x_B, z_val

            best_val = min(v for _, v in cand_entrada) if is_max_fase else max(v for _, v in cand_entrada)
            enter_col = min(j for j, v in cand_entrada if v == best_val)  # Criterio de Bland
            step_info["enter_name"] = names_list[enter_col]

            a_enter = [A_mat[r][enter_col] for r in range(m)]
            y_vec = mat_vec_mul(B_inv_curr, a_enter)
            step_info["y_vec"] = list(y_vec)

            thetas = []
            theta_strs = []
            for r in range(m):
                if y_vec[r] > 0:
                    th = x_B[r] / y_vec[r]
                    thetas.append((r, th))
                    theta_strs.append(rf"\frac{{{fmt_latex_frac(x_B[r])}}}{{{fmt_latex_frac(y_vec[r])}}}")
                else:
                    theta_strs.append("-")
            step_info["theta_strs"] = theta_strs

            if not thetas:
                step_info["status"] = "no_acotada"
                historial.append(step_info)
                return "no_acotada", base_idx, B_inv_curr, x_B, z_val

            min_th = min(th for _, th in thetas)
            tied_rows = [r for r, th in thetas if th == min_th]
            art_tied = [r for r in tied_rows if base_idx[r] in art_indices]
            leave_row = art_tied[0] if art_tied else min(tied_rows, key=lambda r: base_idx[r])

            step_info["theta_min"] = min_th
            step_info["leave_name"] = names_list[base_idx[leave_row]]
            step_info["leave_row"] = leave_row + 1
            step_info["pivote"] = y_vec[leave_row]

            piv = y_vec[leave_row]
            e_col = [(Fraction(1) / piv) if r == leave_row else (-y_vec[r] / piv) for r in range(m)]
            E_mat = [[Fraction(1) if r == c else Fraction(0) for c in range(m)] for r in range(m)]
            for r in range(m):
                E_mat[r][leave_row] = e_col[r]

            B_inv_next = mat_mul(E_mat, B_inv_curr)
            base_next = list(base_idx)
            base_next[leave_row] = enter_col

            step_info["e_col"] = e_col
            step_info["E_mat"] = E_mat
            step_info["B_inv_next"] = B_inv_next
            historial.append(step_info)

            base_idx = base_next
            B_inv_curr = B_inv_next

        return "max_iter", base_idx, B_inv_curr, x_B, z_val

    necesita_art = prep["necesita_artificiales"]

    # Si elige M Grande Revisado con M numérica muy grande (M = 10^5)
    if variante == "M Grande Revisado" and necesita_art:
        M_BIG = Fraction(100000)
        c_m = list(c_std) + [(-M_BIG if is_max else M_BIG) for _ in art_indices]
        st_m, base_indices, B_inv, x_B_opt, z_m = correr_fase_rev(
            1, is_max, c_m, A_amp, all_names_amp, base_indices, B_inv
        )
        if st_m == "no_acotada":
            return {"estado": "no_acotada", "historial": historial, "necesita_fase1": False}
        # Verificar si quedó artificial > 0
        for r, idx_b in enumerate(base_indices):
            if idx_b in art_indices and x_B_opt[r] > 0:
                return {"estado": "no_factible", "historial": historial, "w_val": x_B_opt[r], "necesita_fase1": False}
        # Reconstruir en espacio estándar
        c_B_opt = [c_m[i] for i in base_indices]
        cB_Binv_opt = vec_mat_mul(c_B_opt, B_inv)
        z_opt = sum(c_std[base_indices[r]] * x_B_opt[r] for r in range(m) if base_indices[r] < len(var_names))
    else:
        if necesita_art:
            c_f1 = [Fraction(0)] * len(var_names) + [Fraction(1)] * len(art_indices)
            st_f1, base_indices, B_inv, x_B_f1, w_val = correr_fase_rev(
                1, False, c_f1, A_amp, all_names_amp, base_indices, B_inv
            )
            if w_val > 0:
                return {"estado": "no_factible", "historial": historial, "w_val": w_val, "necesita_fase1": True}
            # Caso 3: eliminar artificial degenerada en la base si w = 0
            for r in range(m):
                if base_indices[r] in art_indices:
                    for j in range(len(var_names)):
                        if j not in base_indices:
                            col_a = [A_amp[row][j] for row in range(m)]
                            y_v = mat_vec_mul(B_inv, col_a)
                            if y_v[r] != 0:
                                piv = y_v[r]
                                E_m = [[Fraction(1) if row == col else Fraction(0) for col in range(m)] for row in range(m)]
                                for row in range(m):
                                    E_m[row][r] = (Fraction(1) / piv) if row == r else (-y_v[row] / piv)
                                B_inv = mat_mul(E_m, B_inv)
                                base_indices[r] = j
                                break

        st_f2, base_indices, B_inv, x_B_opt, z_opt = correr_fase_rev(
            2 if necesita_art else 1, is_max, c_std, A_std, var_names, base_indices, B_inv
        )
        if st_f2 == "no_acotada":
            return {"estado": "no_acotada", "historial": historial, "necesita_fase1": necesita_art}

        c_B_opt = [c_std[i] for i in base_indices]
        cB_Binv_opt = vec_mat_mul(c_B_opt, B_inv)

    x_std_opt = [Fraction(0)] * len(var_names)
    for r, col_idx in enumerate(base_indices):
        if col_idx < len(var_names):
            x_std_opt[col_idx] = x_B_opt[r]

    x_orig_opt = [Fraction(0)] * prep["n_orig"]
    for item in prep["var_map"]:
        orig_j = item[0]
        if item[1] == "+1":
            x_orig_opt[orig_j] = x_std_opt[item[2]]
        elif item[1] == "-1":
            x_orig_opt[orig_j] = -x_std_opt[item[2]]
        else:
            x_orig_opt[orig_j] = x_std_opt[item[2]] - x_std_opt[item[3]]

    nb_opt = [j for j in range(len(var_names)) if j not in base_indices]
    multiple_vars = []
    for j in nb_opt:
        col_a = [A_std[r][j] for r in range(m)]
        rc = sum(cB_Binv_opt[r] * col_a[r] for r in range(m)) - c_std[j]
        if rc == 0:
            multiple_vars.append(var_names[j])

    return {
        "estado": "optimo",
        "historial": historial,
        "var_names": var_names,
        "base_opt": base_indices,
        "B_inv_opt": B_inv,
        "x_B_opt": x_B_opt,
        "x_std_opt": x_std_opt,
        "x_orig_opt": x_orig_opt,
        "z_opt": z_opt,
        "y_dual_std": cB_Binv_opt,
        "multiple_vars": multiple_vars,
        "necesita_fase1": necesita_art
    }

# ==============================================================================
# MOTOR 2: SIMPLEX TABULAR (ESTÁNDAR, M GRANDE SIMBÓLICA aM+b Y DOS FASES TABULAR)
# ==============================================================================
def resolver_simplex_tabular(prep, metodo_tab="M Grande Tabular (aM + b)"):
    """
    Construye las tablas completas exactamente como en Gym 3 (págs. 15, 30-32, 36):
    Columnas: Base | z | variables | Sol. | Razón theta
    Soporta expresiones simbólicas exactas a*M + b en el renglón z_j - c_j.
    """
    m = prep["m"]
    is_max = prep["is_max"]
    b_std = prep["b_std"]
    var_names = prep["var_names"]
    all_names_amp = prep["all_names_amp"]
    art_indices = prep["art_indices"]
    base_idx = list(prep["base_indices"])
    A_amp = prep["A_amp"]
    c_std = prep["c_std"]
    necesita_art = prep["necesita_artificiales"]

    tablas = []

    if metodo_tab == "M Grande Tabular (aM + b)" or not necesita_art:
        n_tot = len(all_names_amp)
        # Cada celda del renglón z_j - c_j es una tupla (coef_M, const)
        # Al despejar z - sum(c_j x_j) +/- M sum(a_i) = 0:
        row_z = [(Fraction(0), -c_std[j]) for j in range(len(var_names))]
        for _ in art_indices:
            # Si max: z ... + M a_i = 0 => +M; si min: z ... - M a_i = 0 => -M
            row_z.append((Fraction(1) if is_max else Fraction(-1), Fraction(0)))
        sol_z = (Fraction(0), Fraction(0))

        rows = [list(A_amp[r]) for r in range(m)]
        rhs = list(b_std)

        # Volver unitarios los vectores de las artificiales en el renglón z_j - c_j
        for r in range(m):
            if base_idx[r] in art_indices:
                factor_m = -row_z[base_idx[r]][0]  # -1 si max, +1 si min
                for j in range(n_tot):
                    row_z[j] = (row_z[j][0] + factor_m * rows[r][j], row_z[j][1])
                sol_z = (sol_z[0] + factor_m * rhs[r], sol_z[1])

        for it in range(1, 50):
            # Evaluar criterio de entrada lexicográfico (coef_M, const)
            cand = []
            for j in range(n_tot):
                if j not in base_idx:
                    cm, cb = row_z[j]
                    if is_max and (cm < 0 or (cm == 0 and cb < 0)):
                        cand.append((j, (cm, cb)))
                    elif (not is_max) and (cm > 0 or (cm == 0 and cb > 0)):
                        cand.append((j, (cm, cb)))

            # Construir DataFrame de la tabla actual
            z_display = [fmt_m_expr(row_z[j][0], row_z[j][1]) for j in range(n_tot)]
            sol_z_disp = fmt_m_expr(sol_z[0], sol_z[1])

            if not cand:
                tablas.append({
                    "titulo": f"Tabla {it} (Óptima / Final)",
                    "headers": ["Base", "z"] + all_names_amp + ["Sol.", "Razón θ"],
                    "row_z": ["z_j - c_j", "1"] + z_display + [sol_z_disp, "—"],
                    "rows": [
                        [all_names_amp[base_idx[r]], "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r]), "—"]
                        for r in range(m)
                    ],
                    "nota": "✅ Criterio de optimalidad alcanzado."
                })
                break

            best_tuple = min(v for _, v in cand) if is_max else max(v for _, v in cand)
            enter_col = min(j for j, v in cand if v == best_tuple)

            thetas = []
            theta_col_disp = []
            for r in range(m):
                if rows[r][enter_col] > 0:
                    th = rhs[r] / rows[r][enter_col]
                    thetas.append((r, th))
                    theta_col_disp.append(f"{fmt_frac(rhs[r])} / {fmt_frac(rows[r][enter_col])} = {fmt_frac(th)}")
                else:
                    theta_col_disp.append("-")

            if not thetas:
                tablas.append({
                    "titulo": f"Tabla {it} (Solución No Acotada)",
                    "headers": ["Base", "z"] + all_names_amp + ["Sol.", "Razón θ"],
                    "row_z": ["z_j - c_j", "1"] + z_display + [sol_z_disp, "—"],
                    "rows": [
                        [all_names_amp[base_idx[r]], "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r]), "-"]
                        for r in range(m)
                    ],
                    "nota": f"🚨 Entra {all_names_amp[enter_col]}, pero todos los y_i ≤ 0. Solución No Acotada."
                })
                break

            min_th = min(th for _, th in thetas)
            tied = [r for r, th in thetas if th == min_th]
            art_t = [r for r in tied if base_idx[r] in art_indices]
            leave_row = art_t[0] if art_t else min(tied, key=lambda r: base_idx[r])
            theta_col_disp[leave_row] += "  ← Sale"

            tablas.append({
                "titulo": f"Tabla {it} — Entra {all_names_amp[enter_col]}, Sale {all_names_amp[base_idx[leave_row]]}",
                "headers": ["Base", "z"] + all_names_amp + ["Sol.", "Razón θ"],
                "row_z": ["z_j - c_j", "1"] + z_display + [sol_z_disp, "—"],
                "rows": [
                    [all_names_amp[base_idx[r]], "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r]), theta_col_disp[r]]
                    for r in range(m)
                ],
                "nota": f"Elemento pivote: {fmt_frac(rows[leave_row][enter_col])} (renglón {leave_row+1}, columna {all_names_amp[enter_col]})."
            })

            # Gauss-Jordan
            piv = rows[leave_row][enter_col]
            rows[leave_row] = [val / piv for val in rows[leave_row]]
            rhs[leave_row] = rhs[leave_row] / piv

            fm_z, fb_z = row_z[enter_col]
            for j in range(n_tot):
                row_z[j] = (row_z[j][0] - fm_z * rows[leave_row][j], row_z[j][1] - fb_z * rows[leave_row][j])
            sol_z = (sol_z[0] - fm_z * rhs[leave_row], sol_z[1] - fb_z * rhs[leave_row])

            for r in range(m):
                if r != leave_row:
                    factor = rows[r][enter_col]
                    rows[r] = [rows[r][j] - factor * rows[leave_row][j] for j in range(n_tot)]
                    rhs[r] = rhs[r] - factor * rhs[leave_row]

            base_idx[leave_row] = enter_col

    else:
        # DOS FASES TABULAR (con dos renglones w_j - c_j y z_j - c_j en Fase 1 como Gym 3 pág. 36)
        n_tot = len(all_names_amp)
        row_w = [Fraction(0)] * len(var_names) + [Fraction(-1)] * len(art_indices)
        sol_w = Fraction(0)
        row_z = [-c_std[j] for j in range(len(var_names))] + [Fraction(0)] * len(art_indices)
        sol_z = Fraction(0)

        rows = [list(A_amp[r]) for r in range(m)]
        rhs = list(b_std)

        for r in range(m):
            if base_idx[r] in art_indices:
                for j in range(n_tot):
                    row_w[j] += rows[r][j]
                sol_w += rhs[r]

        # Fase 1 (Minimizar w)
        for it in range(1, 40):
            cand = [(j, row_w[j]) for j in range(n_tot) if j not in base_idx and row_w[j] > 0]
            if not cand:
                tablas.append({
                    "titulo": f"Fase I — Tabla {it} (Fin de Fase I: w = {fmt_frac(sol_w)})",
                    "headers": ["Base", "w", "z"] + all_names_amp + ["Sol.", "Razón θ"],
                    "row_w": ["w_j - c_j", "1", "0"] + [fmt_frac(x) for x in row_w] + [fmt_frac(sol_w), "—"],
                    "row_z": ["z_j - c_j", "0", "1"] + [fmt_frac(x) for x in row_z] + [fmt_frac(sol_z), "—"],
                    "rows": [
                        [all_names_amp[base_idx[r]], "0", "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r]), "—"]
                        for r in range(m)
                    ],
                    "nota": "✅ Región factible encontrada (w = 0). Se eliminan w y las columnas artificiales para pasar a Fase II." if sol_w == 0 else "❌ w > 0: Solución No Factible."
                })
                break

            best_v = max(v for _, v in cand)
            enter_col = min(j for j, v in cand if v == best_v)
            thetas = [(r, rhs[r] / rows[r][enter_col]) for r in range(m) if rows[r][enter_col] > 0]
            theta_disp = [f"{fmt_frac(rhs[r])}/{fmt_frac(rows[r][enter_col])}" if rows[r][enter_col] > 0 else "-" for r in range(m)]
            min_th = min(th for _, th in thetas)
            tied = [r for r, th in thetas if th == min_th]
            art_t = [r for r in tied if base_idx[r] in art_indices]
            leave_row = art_t[0] if art_t else min(tied, key=lambda r: base_idx[r])
            theta_disp[leave_row] += " ← Sale"

            tablas.append({
                "titulo": f"Fase I — Tabla {it} (Entra {all_names_amp[enter_col]}, Sale {all_names_amp[base_idx[leave_row]]})",
                "headers": ["Base", "w", "z"] + all_names_amp + ["Sol.", "Razón θ"],
                "row_w": ["w_j - c_j", "1", "0"] + [fmt_frac(x) for x in row_w] + [fmt_frac(sol_w), "—"],
                "row_z": ["z_j - c_j", "0", "1"] + [fmt_frac(x) for x in row_z] + [fmt_frac(sol_z), "—"],
                "rows": [
                    [all_names_amp[base_idx[r]], "0", "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r]), theta_disp[r]]
                    for r in range(m)
                ],
                "nota": f"Pivote = {fmt_frac(rows[leave_row][enter_col])}"
            })

            piv = rows[leave_row][enter_col]
            rows[leave_row] = [val / piv for val in rows[leave_row]]
            rhs[leave_row] /= piv
            fw = row_w[enter_col]
            fz = row_z[enter_col]
            row_w = [row_w[j] - fw * rows[leave_row][j] for j in range(n_tot)]
            sol_w -= fw * rhs[leave_row]
            row_z = [row_z[j] - fz * rows[leave_row][j] for j in range(n_tot)]
            sol_z -= fz * rhs[leave_row]
            for r in range(m):
                if r != leave_row:
                    fac = rows[r][enter_col]
                    rows[r] = [rows[r][j] - fac * rows[leave_row][j] for j in range(n_tot)]
                    rhs[r] -= fac * rhs[leave_row]
            base_idx[leave_row] = enter_col

        # Si w == 0, continuar Fase 2 sin artificiales
        if sol_w == 0:
            n_std = len(var_names)
            row_z2 = row_z[:n_std]
            rows2 = [r[:n_std] for r in rows]
            for it in range(1, 40):
                cand = [
                    (j, row_z2[j]) for j in range(n_std)
                    if j not in base_idx and ((is_max and row_z2[j] < 0) or (not is_max and row_z2[j] > 0))
                ]
                if not cand:
                    tablas.append({
                        "titulo": f"Fase II — Tabla {it} (Tabla Óptima Final)",
                        "headers": ["Base", "z"] + var_names + ["Sol.", "Razón θ"],
                        "row_z": ["z_j - c_j", "1"] + [fmt_frac(x) for x in row_z2] + [fmt_frac(sol_z), "—"],
                        "rows": [
                            [var_names[base_idx[r]], "0"] + [fmt_frac(rows2[r][j]) for j in range(n_std)] + [fmt_frac(rhs[r]), "—"]
                            for r in range(m)
                        ],
                        "nota": f"✅ Solución Óptima alcanzada: z = {fmt_frac(sol_z)}."
                    })
                    break
                best_v = min(v for _, v in cand) if is_max else max(v for _, v in cand)
                enter_col = min(j for j, v in cand if v == best_v)
                thetas = [(r, rhs[r] / rows2[r][enter_col]) for r in range(m) if rows2[r][enter_col] > 0]
                theta_disp = [f"{fmt_frac(rhs[r])}/{fmt_frac(rows2[r][enter_col])}" if rows2[r][enter_col] > 0 else "-" for r in range(m)]
                if not thetas:
                    tablas.append({
                        "titulo": f"Fase II — Tabla {it} (Solución No Acotada)",
                        "headers": ["Base", "z"] + var_names + ["Sol.", "Razón θ"],
                        "row_z": ["z_j - c_j", "1"] + [fmt_frac(x) for x in row_z2] + [fmt_frac(sol_z), "—"],
                        "rows": [
                            [var_names[base_idx[r]], "0"] + [fmt_frac(rows2[r][j]) for j in range(n_std)] + [fmt_frac(rhs[r]), "-"]
                            for r in range(m)
                        ],
                        "nota": f"🚨 Entra {var_names[enter_col]}, pero todos los y_i ≤ 0. Solución No Acotada."
                    })
                    break
                min_th = min(th for _, th in thetas)
                leave_row = min([r for r, th in thetas if th == min_th], key=lambda r: base_idx[r])
                theta_disp[leave_row] += " ← Sale"

                tablas.append({
                    "titulo": f"Fase II — Tabla {it} (Entra {var_names[enter_col]}, Sale {var_names[base_idx[leave_row]]})",
                    "headers": ["Base", "z"] + var_names + ["Sol.", "Razón θ"],
                    "row_z": ["z_j - c_j", "1"] + [fmt_frac(x) for x in row_z2] + [fmt_frac(sol_z), "—"],
                    "rows": [
                        [var_names[base_idx[r]], "0"] + [fmt_frac(rows2[r][j]) for j in range(n_std)] + [fmt_frac(rhs[r]), theta_disp[r]]
                        for r in range(m)
                    ],
                    "nota": f"Pivote = {fmt_frac(rows2[leave_row][enter_col])}"
                })

                piv = rows2[leave_row][enter_col]
                rows2[leave_row] = [val / piv for val in rows2[leave_row]]
                rhs[leave_row] /= piv
                fz = row_z2[enter_col]
                row_z2 = [row_z2[j] - fz * rows2[leave_row][j] for j in range(n_std)]
                sol_z -= fz * rhs[leave_row]
                for r in range(m):
                    if r != leave_row:
                        fac = rows2[r][enter_col]
                        rows2[r] = [rows2[r][j] - fac * rows2[leave_row][j] for j in range(n_std)]
                        rhs[r] -= fac * rhs[leave_row]
                base_idx[leave_row] = enter_col

    return tablas

# ==============================================================================
# MOTOR 3: MÉTODO DUAL SIMPLEX (GYM 4, SECCIÓN 4.5, PÁGS. 26-28)
# ==============================================================================
def resolver_dual_simplex(obj_type, c_orig, A_orig, signos_orig, b_orig):
    """
    Implementa el Método Dual Simplex de Gym 4 (pág. 26):
    1. Convierte >= a <= multiplicando por -1 y = a dos restricciones <= y >= (multiplicada por -1).
    2. Agrega variables de holgura para tener base inicial con x_{Bi} < 0 y optimalidad dual inicial.
    """
    m_orig = len(A_orig)
    n = len(c_orig)
    is_max = (obj_type == "Maximizar")

    A_ds = []
    b_ds = []
    for i in range(m_orig):
        row = [to_frac(A_orig[i][j]) for j in range(n)]
        bi = to_frac(b_orig[i])
        s = signos_orig[i]
        if s == "<=":
            A_ds.append(row)
            b_ds.append(bi)
        elif s == ">=":
            A_ds.append([-x for x in row])
            b_ds.append(-bi)
        else:  # Equivalencia 3: igualdad a <= y >= (multiplicada por -1)
            A_ds.append(row)
            b_ds.append(bi)
            A_ds.append([-x for x in row])
            b_ds.append(-bi)

    m = len(A_ds)
    var_names = [f"x_{j+1}" for j in range(n)] + [f"x_{n+i+1}" for i in range(m)]
    n_tot = len(var_names)

    rows = [A_ds[i] + [Fraction(1) if r == i else Fraction(0) for r in range(m)] for i in range(m)]
    rhs = list(b_ds)
    row_z = [-to_frac(c_orig[j]) for j in range(n)] + [Fraction(0)] * m
    sol_z = Fraction(0)
    base_idx = [n + i for i in range(m)]

    # Verificar condición de optimalidad inicial (z_j - c_j >= 0 en Max, o <= 0 en Min)
    opt_inicial = all(row_z[j] >= 0 for j in range(n_tot)) if is_max else all(row_z[j] <= 0 for j in range(n_tot))
    if not opt_inicial:
        return {"valido": False, "mensaje": "El modelo no cumple la condición de optimalidad dual inicial (z_j - c_j debe ser >= 0 en Max o <= 0 en Min). Usa Dos Fases o M Grande."}

    pasos_ds = []
    for it in range(1, 50):
        neg_rows = [(r, rhs[r]) for r in range(m) if rhs[r] < 0]
        if not neg_rows:
            pasos_ds.append({
                "titulo": f"Iteración {it} (Óptima y Factible)",
                "headers": ["Base", "z"] + var_names + ["Sol."],
                "row_z": ["z_j - c_j", "1"] + [fmt_frac(x) for x in row_z] + [fmt_frac(sol_z)],
                "rows": [[var_names[base_idx[r]], "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r])] for r in range(m)],
                "nota": f"✅ Todos los x_Bi ≥ 0. Solución óptima: z = {fmt_frac(sol_z)}."
            })
            break

        # Variable de salida: el x_Bi más negativo
        min_b = min(val for _, val in neg_rows)
        leave_row = min(r for r, val in neg_rows if val == min_b)

        # Variable de entrada: max { (z_j - c_j)/y_{rj} | y_{rj} < 0 } (o min según signo)
        cand = []
        razones_str = []
        for j in range(n_tot):
            yrj = rows[leave_row][j]
            if j not in base_idx and yrj < 0:
                ratio = row_z[j] / yrj
                cand.append((j, ratio))
                razones_str.append(f"{var_names[j]}: ({fmt_frac(row_z[j])})/({fmt_frac(yrj)}) = {fmt_frac(ratio)}")

        if not cand:
            pasos_ds.append({
                "titulo": f"Iteración {it} (Solución No Factible)",
                "headers": ["Base", "z"] + var_names + ["Sol."],
                "row_z": ["z_j - c_j", "1"] + [fmt_frac(x) for x in row_z] + [fmt_frac(sol_z)],
                "rows": [[var_names[base_idx[r]], "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r])] for r in range(m)],
                "nota": f"❌ Sale {var_names[base_idx[leave_row]]}, pero todos los y_ij ≥ 0. El problema es No Factible."
            })
            return {"valido": True, "estado": "no_factible", "pasos": pasos_ds}

        # Como y_rj < 0 y row_z >= 0 (max) o <= 0 (min), elegimos el cociente más cercano a cero
        best_r = max(val for _, val in cand) if is_max else min(val for _, val in cand)
        enter_col = min(j for j, val in cand if val == best_r)

        pasos_ds.append({
            "titulo": f"Iteración {it} — Sale {var_names[base_idx[leave_row]]} (x_B = {fmt_frac(rhs[leave_row])}), Entra {var_names[enter_col]}",
            "headers": ["Base", "z"] + var_names + ["Sol."],
            "row_z": ["z_j - c_j", "1"] + [fmt_frac(x) for x in row_z] + [fmt_frac(sol_z)],
            "rows": [[var_names[base_idx[r]], "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r])] for r in range(m)],
            "nota": f"Razones duales: {', '.join(razones_str)} | Pivote = {fmt_frac(rows[leave_row][enter_col])}"
        })

        piv = rows[leave_row][enter_col]
        rows[leave_row] = [val / piv for val in rows[leave_row]]
        rhs[leave_row] /= piv
        fz = row_z[enter_col]
        row_z = [row_z[j] - fz * rows[leave_row][j] for j in range(n_tot)]
        sol_z -= fz * rhs[leave_row]
        for r in range(m):
            if r != leave_row:
                fac = rows[r][enter_col]
                rows[r] = [rows[r][j] - fac * rows[leave_row][j] for j in range(n_tot)]
                rhs[r] -= fac * rhs[leave_row]
        base_idx[leave_row] = enter_col

    return {"valido": True, "estado": "optimo", "pasos": pasos_ds, "z_opt": sol_z}

# ==============================================================================
# MOTOR 4: MÉTODO SIMPLEX MODIFICADO PARA PROGRAMACIÓN DE METAS (GYM 5, PÁG. 27)
# ==============================================================================
def resolver_programacion_metas(n_vars, metas_data, estruc_data):
    """
    Implementa el Método Simplex Modificado para Programación de Metas (Gym 5, págs. 27-29)
    con niveles de prioridad P_1 >> P_2 >> ... >> P_K y pesos diferenciales.
    """
    m_metas = len(metas_data)
    m_est = len(estruc_data)
    m_tot = m_metas + m_est

    # Variables: x_1..x_n, d_1-, d_1+, ..., d_m-, d_m+, holguras estructurales s_k
    var_names = [f"x_{j+1}" for j in range(n_vars)]
    for i in range(m_metas):
        var_names.extend([f"d_{i+1}^-", f"d_{i+1}^+"])
    for k in range(m_est):
        var_names.append(f"s_{k+1}")

    n_tot = len(var_names)
    rows = []
    rhs = []
    base_idx = []

    # Construir restricciones meta: sum(a_ij x_j) + d_i^- - d_i^+ = b_i
    for i, meta in enumerate(metas_data):
        row = [to_frac(meta["a"][j]) for j in range(n_vars)] + [Fraction(0)] * (2 * m_metas + m_est)
        col_dm = n_vars + 2 * i
        col_dp = n_vars + 2 * i + 1
        row[col_dm] = Fraction(1)
        row[col_dp] = Fraction(-1)
        rows.append(row)
        rhs.append(to_frac(meta["b"]))
        base_idx.append(col_dm)  # d_i^- es variable básica inicial (Gym 5, pág. 27)

    # Construir restricciones estructurales (<=)
    for k, est in enumerate(estruc_data):
        row = [to_frac(est["a"][j]) for j in range(n_vars)] + [Fraction(0)] * (2 * m_metas + m_est)
        col_s = n_vars + 2 * m_metas + k
        row[col_s] = Fraction(1)
        rows.append(row)
        rhs.append(to_frac(est["b"]))
        base_idx.append(col_s)

    # Identificar niveles de prioridad K
    max_p = max(meta["prioridad"] for meta in metas_data)
    # Renglones z_j - c_j por cada prioridad k = 1..max_p (despejando Z_Pk - sum(w * d) = 0 => -w)
    z_rows = [[Fraction(0)] * n_tot for _ in range(max_p)]
    z_rhs = [Fraction(0)] * max_p

    for i, meta in enumerate(metas_data):
        pk = meta["prioridad"] - 1
        col_dm = n_vars + 2 * i
        col_dp = n_vars + 2 * i + 1
        w_m = to_frac(meta["peso_dm"])
        w_p = to_frac(meta["peso_dp"])
        z_rows[pk][col_dm] -= w_m
        z_rows[pk][col_dp] -= w_p

    # Volver unitarias las columnas básicas d_i^- en todos los renglones P_k (Gym 5, pág. 28)
    for i in range(m_metas):
        col_dm = n_vars + 2 * i
        for pk in range(max_p):
            if z_rows[pk][col_dm] != 0:
                fac = -z_rows[pk][col_dm]
                for j in range(n_tot):
                    z_rows[pk][j] += fac * rows[i][j]
                z_rhs[pk] += fac * rhs[i]

    pasos_metas = []
    # Algoritmo Simplex Modificado paso a paso (Gym 5, págs. 27-28)
    k = 0
    iter_global = 0
    while k < max_p and iter_global < 50:
        iter_global += 1
        # Paso 2: Si z_rhs[k] == 0, meta alcanzada, pasar a k + 1
        if z_rhs[k] == 0:
            k += 1
            continue

        # Paso 3: En el renglón P_{k+1}, buscar el mayor positivo tal que NO haya negativos
        # en prioridades superiores (0 .. k-1) en esa misma columna (Gym 5, pág. 27)
        cand = []
        for j in range(n_tot):
            if j not in base_idx and z_rows[k][j] > 0:
                bloqueada = any(z_rows[prev][j] < 0 for prev in range(k))
                if not bloqueada:
                    cand.append((j, z_rows[k][j]))

        if not cand:
            k += 1
            continue

        best_val = max(v for _, v in cand)
        enter_col = min(j for j, v in cand if v == best_val)

        thetas = [(r, rhs[r] / rows[r][enter_col]) for r in range(m_tot) if rows[r][enter_col] > 0]
        if not thetas:
            break
        min_th = min(th for _, th in thetas)
        leave_row = min([r for r, th in thetas if th == min_th], key=lambda r: base_idx[r])

        pasos_metas.append({
            "titulo": f"Iteración {iter_global} (Evaluando Prioridad P_{k+1}) — Entra {var_names[enter_col]}, Sale {var_names[base_idx[leave_row]]}",
            "headers": ["Base"] + var_names + ["Sol."],
            "z_rows": [[f"P_{p+1}(z_j - c_j)"] + [fmt_frac(x) for x in z_rows[p]] + [fmt_frac(z_rhs[p])] for p in range(max_p)],
            "rows": [[var_names[base_idx[r]]] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r])] for r in range(m_tot)],
            "nota": f"Pivote = {fmt_frac(rows[leave_row][enter_col])} | Faltante actual en P_{k+1}: {fmt_frac(z_rhs[k])}"
        })

        piv = rows[leave_row][enter_col]
        rows[leave_row] = [val / piv for val in rows[leave_row]]
        rhs[leave_row] /= piv

        for p in range(max_p):
            fp = z_rows[p][enter_col]
            z_rows[p] = [z_rows[p][j] - fp * rows[leave_row][j] for j in range(n_tot)]
            z_rhs[p] -= fp * rhs[leave_row]

        for r in range(m_tot):
            if r != leave_row:
                fac = rows[r][enter_col]
                rows[r] = [rows[r][j] - fac * rows[leave_row][j] for j in range(n_tot)]
                rhs[r] -= fac * rhs[leave_row]

        base_idx[leave_row] = enter_col

    pasos_metas.append({
        "titulo": "Tabla Final de Programación de Metas",
        "headers": ["Base"] + var_names + ["Sol."],
        "z_rows": [[f"P_{p+1}(z_j - c_j)"] + [fmt_frac(x) for x in z_rows[p]] + [fmt_frac(z_rhs[p])] for p in range(max_p)],
        "rows": [[var_names[base_idx[r]]] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r])] for r in range(m_tot)],
        "nota": "✅ Proceso de prioridades completado."
    })

    sol_vars = [Fraction(0)] * n_tot
    for r, col_b in enumerate(base_idx):
        sol_vars[col_b] = rhs[r]

    resumen_metas = []
    for i, meta in enumerate(metas_data):
        dm_val = sol_vars[n_vars + 2 * i]
        dp_val = sol_vars[n_vars + 2 * i + 1]
        if dm_val == 0 and dp_val == 0:
            estado = "✓ Cumple Exacta"
            detalle = "0"
        elif dm_val > 0:
            estado = "✗ Faltante (d⁻ > 0)" if meta["peso_dm"] > 0 else "✓ Cumple (por debajo)"
            detalle = f"Faltan {fmt_frac(dm_val)}"
        else:
            estado = "✗ Excedente (d⁺ > 0)" if meta["peso_dp"] > 0 else "✓ Cumple (superada)"
            detalle = f"Sobran {fmt_frac(dp_val)}"

        resumen_metas.append({
            "Meta": f"Meta {i+1} (P_{meta['prioridad']})",
            "d_i⁻": fmt_frac(dm_val),
            "d_i⁺": fmt_frac(dp_val),
            "Estado": estado,
            "Falta / Sobra": detalle
        })

    return {
        "pasos": pasos_metas,
        "x_vals": sol_vars[:n_vars],
        "resumen_metas": resumen_metas,
        "z_rhs": z_rhs
    }

# ==============================================================================
# NAVEGACIÓN PRINCIPAL POR GIMNASIOS (1 AL 5)
# ==============================================================================
st.sidebar.header("🧭 Navegación por Gimnasio")
modulo = st.sidebar.radio(
    "Selecciona el Módulo del Curso:",
    [
        "🏛️ Gym 1 y 2: Teoría de Sistemas y Método Gráfico 2D",
        "⚙️ Gym 3: Método Simplex (Revisado y Tabular)",
        "⚖️ Gym 4: Dualidad, Dual Simplex y Sensibilidad",
        "🎯 Gym 5: Programación de Metas (Prioridades P_k)"
    ]
)

# ==============================================================================
# MÓDULO A: GYM 1 Y GYM 2 (SISTEMAS + MÉTODO GRÁFICO 2 VARIABLES)
# ==============================================================================
if modulo == "🏛️ Gym 1 y 2: Teoría de Sistemas y Método Gráfico 2D":
    st.header("🏛️ Gimnasio 1 (Teoría de Sistemas) y Gimnasio 2 (Método Gráfico 2D)")

    col_g1, col_g2 = st.columns([1, 1.3])
    with col_g1:
        st.subheader("1. Análisis Sistémico y Complejidad (Gym 1)")
        n_elem = st.number_input("Número de elementos del sistema (n):", min_value=1, max_value=50, value=6)
        c_max = (n_elem * (n_elem - 1)) // 2 + n_elem
        st.latex(rf"C = \frac{{n(n-1)}}{{2}} + n = \frac{{{n_elem}({n_elem}-1)}}{{2}} + {n_elem} = {c_max}")
        st.info(
            "**Componentes del Sistema (Gym 1, pág. 5):**\n"
            "- **Entradas:** Recursos $b_i$, costos $c_j$ y coeficientes tecnológicos $a_{ij}$.\n"
            "- **Proceso (Caja Negra):** Algoritmo Simplex / Revisado.\n"
            "- **Salidas:** Vector óptimo $x^*$, valor $z^*$ y precios sombra $y^*$.\n"
            "- **Retroalimentación:** Análisis de sensibilidad ($\Delta b_i, \Delta c_j$)."
        )

    with col_g2:
        st.subheader("2. Método Gráfico 2D y Región Factible (Gym 2)")
        g_obj = st.selectbox("Objetivo (2 variables):", ["Maximizar", "Minimizar"], key="g2_obj")
        c1_g = st.number_input("c₁ (coeficiente de x₁):", value=40.0)
        c2_g = st.number_input("c₂ (coeficiente de x₂):", value=30.0)
        m_g = st.number_input("Número de restricciones:", min_value=1, max_value=6, value=3)

        A_g, s_g, b_g = [], [], []
        for i in range(m_g):
            cc = st.columns(4)
            a1 = cc[0].number_input(f"a_{i+1},1", value=[4.0, 0.0, 6.0][i] if i < 3 else 1.0, key=f"g2_a1_{i}")
            a2 = cc[1].number_input(f"a_{i+1},2", value=[5.0, 1.0, 3.0][i] if i < 3 else 1.0, key=f"g2_a2_{i}")
            sg = cc[2].selectbox("Signo", ["<=", ">=", "="], key=f"g2_s_{i}")
            bi = cc[3].number_input(f"b_{i+1}", value=[200.0, 25.0, 210.0][i] if i < 3 else 10.0, key=f"g2_b_{i}")
            A_g.append([a1, a2])
            s_g.append(sg)
            b_g.append(bi)

        if st.button("📊 Graficar Región Factible y Puntos Extremos", type="primary"):
            fig, ax = plt.subplots(figsize=(7, 5))
            max_x = max([abs(b_g[i] / A_g[i][0]) for i in range(m_g) if A_g[i][0] != 0] + [10]) * 1.25
            max_y = max([abs(b_g[i] / A_g[i][1]) for i in range(m_g) if A_g[i][1] != 0] + [10]) * 1.25
            x_vals = np.linspace(0, max_x, 400)
            y_vals = np.linspace(0, max_y, 400)
            X, Y = np.meshgrid(x_vals, y_vals)

            feasible = (X >= 0) & (Y >= 0)
            for i in range(m_g):
                lhs = A_g[i][0] * X + A_g[i][1] * Y
                if s_g[i] == "<=":
                    feasible &= (lhs <= b_g[i] + 1e-7)
                elif s_g[i] == ">=":
                    feasible &= (lhs >= b_g[i] - 1e-7)
                else:
                    feasible &= (np.abs(lhs - b_g[i]) <= 0.15)

                if A_g[i][1] != 0:
                    ax.plot(x_vals, (b_g[i] - A_g[i][0] * x_vals) / A_g[i][1], label=f"R{i+1}: {A_g[i][0]}x₁ + {A_g[i][1]}x₂ {s_g[i]} {b_g[i]}")
                elif A_g[i][0] != 0:
                    ax.axvline(b_g[i] / A_g[i][0], label=f"R{i+1}: x₁ {s_g[i]} {b_g[i]/A_g[i][0]:.2f}")

            ax.imshow(feasible.astype(int), extent=(0, max_x, 0, max_y), origin="lower", cmap="Greens", alpha=0.3, aspect="auto")

            # Encontrar vértices por intersección de pares de rectas (incluyendo ejes)
            lines = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)] + [(A_g[i][0], A_g[i][1], b_g[i]) for i in range(m_g)]
            vertices = []
            for p in range(len(lines)):
                for q in range(p + 1, len(lines)):
                    det = lines[p][0] * lines[q][1] - lines[p][1] * lines[q][0]
                    if abs(det) > 1e-9:
                        vx = (lines[p][2] * lines[q][1] - lines[p][1] * lines[q][2]) / det
                        vy = (lines[p][0] * lines[q][2] - lines[p][2] * lines[q][0]) / det
                        if vx >= -1e-7 and vy >= -1e-7:
                            ok = True
                            for i in range(m_g):
                                val_l = A_g[i][0] * vx + A_g[i][1] * vy
                                if s_g[i] == "<=" and val_l > b_g[i] + 1e-6:
                                    ok = False
                                elif s_g[i] == ">=" and val_l < b_g[i] - 1e-6:
                                    ok = False
                                elif s_g[i] == "=" and abs(val_l - b_g[i]) > 1e-6:
                                    ok = False
                            if ok:
                                vertices.append((round(vx, 4), round(vy, 4)))

            vertices = sorted(list(set(vertices)))
            if vertices:
                for idx_v, (vx, vy) in enumerate(vertices):
                    ax.plot(vx, vy, "ro", markersize=7)
                    ax.annotate(f"V{idx_v+1}({vx},{vy})", (vx, vy), textcoords="offset points", xytext=(5, 5), fontsize=8)
                st.pyplot(fig)
                df_v = pd.DataFrame([
                    {"Vértice": f"V{i+1}", "x₁": vx, "x₂": vy, "z = c₁x₁ + c₂x₂": round(c1_g * vx + c2_g * vy, 4)}
                    for i, (vx, vy) in enumerate(vertices)
                ])
                st.table(df_v)
            else:
                st.pyplot(fig)
                st.error("❌ No existe región factible (Solución No Factible).")

# ==============================================================================
# MÓDULO B Y C: GYM 3 Y GYM 4 (SIMPLEX REVISADO, TABULAR, DUAL Y SENSIBILIDAD)
# ==============================================================================
elif modulo in ["⚙️ Gym 3: Método Simplex (Revisado y Tabular)", "⚖️ Gym 4: Dualidad, Dual Simplex y Sensibilidad"]:
    with st.sidebar:
        st.markdown("---")
        st.subheader("🧪 Casos Precargados (Gym 3 y 4)")
        caso_preset = st.selectbox(
            "Cargar ejercicio oficial:",
            [
                "Personalizado",
                "Gym 3 - Simplex Revisado (Pág. 45)",
                "Gym 3 - Dos Fases Revisado (Pág. 51)",
                "Gym 3 - M Grande Revisado (Pág. 48)",
                "Gym 4 - Recipientes de Vidrio / THC (Pág. 21)",
                "Gym 4 - Dual Simplex (Pág. 27)",
                "Trampa: Solución No Acotada (Pokébolas Ej. 1)",
                "Trampa: Solución No Factible",
                "Trampa: Solución Óptima Múltiple (Gym 3 Pág. 20)"
            ]
        )

    if caso_preset == "Gym 3 - Simplex Revisado (Pág. 45)":
        def_obj, def_n, def_m = "Maximizar", 3, 3
        def_c, def_A, def_s, def_b, def_vs = [3.0, 2.0, 5.0], [[1.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 4.0, 0.0]], ["<=", "<=", "<="], [430.0, 460.0, 420.0], [">= 0"] * 3
    elif caso_preset == "Gym 3 - Dos Fases Revisado (Pág. 51)":
        def_obj, def_n, def_m = "Maximizar", 2, 3
        def_c, def_A, def_s, def_b, def_vs = [3.0, 5.0], [[1.0, 0.0], [0.0, 1.0], [3.0, 2.0]], ["<=", "<=", ">="], [4.0, 6.0, 18.0], [">= 0"] * 2
    elif caso_preset == "Gym 3 - M Grande Revisado (Pág. 48)":
        def_obj, def_n, def_m = "Maximizar", 2, 3
        def_c, def_A, def_s, def_b, def_vs = [4.0, 1.0], [[3.0, 1.0], [4.0, 3.0], [1.0, 2.0]], ["=", ">=", "<="], [3.0, 6.0, 4.0], [">= 0"] * 2
    elif caso_preset == "Gym 4 - Recipientes de Vidrio / THC (Pág. 21)":
        def_obj, def_n, def_m = "Maximizar", 4, 3
        def_c, def_A, def_s, def_b, def_vs = [6.0, 10.0, 9.0, 20.0], [[4.0, 9.0, 7.0, 10.0], [1.0, 1.0, 3.0, 40.0], [3.0, 4.0, 2.0, 1.0]], ["<=", "<=", "<="], [600.0, 400.0, 500.0], [">= 0"] * 4
    elif caso_preset == "Gym 4 - Dual Simplex (Pág. 27)":
        def_obj, def_n, def_m = "Minimizar", 2, 3
        def_c, def_A, def_s, def_b, def_vs = [2.0, 1.0], [[3.0, 1.0], [4.0, 3.0], [1.0, 2.0]], [">=", ">=", ">="], [3.0, 6.0, 3.0], [">= 0"] * 2
    elif caso_preset == "Trampa: Solución No Acotada (Pokébolas Ej. 1)":
        def_obj, def_n, def_m = "Maximizar", 2, 2
        def_c, def_A, def_s, def_b, def_vs = [-2.0, 6.0], [[1.0, 1.0], [-1.0, 1.0]], [">=", "<="], [2.0, 1.0], [">= 0"] * 2
    elif caso_preset == "Trampa: Solución No Factible":
        def_obj, def_n, def_m = "Maximizar", 2, 2
        def_c, def_A, def_s, def_b, def_vs = [2.0, 3.0], [[1.0, 1.0], [1.0, 1.0]], [">=", "<="], [5.0, 2.0], [">= 0"] * 2
    elif caso_preset == "Trampa: Solución Óptima Múltiple (Gym 3 Pág. 20)":
        def_obj, def_n, def_m = "Maximizar", 2, 3
        def_c, def_A, def_s, def_b, def_vs = [3.0, 2.0], [[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]], ["<=", "<=", "<="], [4.0, 12.0, 18.0], [">= 0"] * 2
    else:
        def_obj, def_n, def_m = "Maximizar", 3, 3
        def_c, def_A, def_s, def_b, def_vs = [0.0] * 3, [[0.0] * 3 for _ in range(3)], ["<="] * 3, [0.0] * 3, [">= 0"] * 3

    st.subheader("1️⃣ Captura del Modelo de Programación Lineal")
    c_top = st.columns(4)
    obj_type = c_top[0].selectbox("Objetivo:", ["Maximizar", "Minimizar"], index=0 if def_obj == "Maximizar" else 1)
    n_vars = c_top[1].number_input("Variables (n):", min_value=1, max_value=10, value=def_n)
    m_cons = c_top[2].number_input("Restricciones (m):", min_value=1, max_value=10, value=def_m)
    metodo_sel = c_top[3].selectbox(
        "Variante de Solución:",
        [
            "Dos Fases Revisado (Matricial)",
            "M Grande Revisado (Matricial)",
            "M Grande Tabular (aM + b)",
            "Dos Fases Tabular (w_j - c_j y z_j - c_j)",
            "Método Dual Simplex (Gym 4)"
        ]
    )

    cols_c = st.columns(n_vars)
    c_input = [cols_c[j].number_input(f"c_{j+1}", value=float(def_c[j] if j < len(def_c) else 0.0), key=f"mc_{j}_{caso_preset}") for j in range(n_vars)]

    cols_vs = st.columns(n_vars)
    var_signs_input = []
    for j in range(n_vars):
        vs_d = def_vs[j] if j < len(def_vs) else ">= 0"
        var_signs_input.append(cols_vs[j].selectbox(f"Signo x_{j+1}", [">= 0", "<= 0", "No restringida"], index=[">= 0", "<= 0", "No restringida"].index(vs_d), key=f"mvs_{j}_{caso_preset}"))

    A_input, signos_input, b_input = [], [], []
    for i in range(m_cons):
        cols_r = st.columns(n_vars + 2)
        fila = [cols_r[j].number_input(f"a_{i+1},{j+1}", value=float(def_A[i][j] if (i < len(def_A) and j < len(def_A[i])) else 0.0), key=f"ma_{i}_{j}_{caso_preset}") for j in range(n_vars)]
        s_d = def_s[i] if i < len(def_s) else "<="
        sg = cols_r[n_vars].selectbox("Signo", ["<=", ">=", "="], index=["<=", ">=", "="].index(s_d), key=f"ms_{i}_{caso_preset}")
        bi = cols_r[n_vars + 1].number_input(f"b_{i+1}", value=float(def_b[i] if i < len(def_b) else 0.0), key=f"mb_{i}_{caso_preset}")
        A_input.append(fila)
        signos_input.append(sg)
        b_input.append(bi)

    if st.button("🚀 Ejecutar Algoritmo Completo", type="primary", use_container_width=True):
        prep = preparar_modelo_universal(obj_type, c_input, A_input, signos_input, b_input, var_signs_input)
        var_rev = "M Grande Revisado" if metodo_sel == "M Grande Revisado (Matricial)" else "Dos Fases Revisado"
        res_rev = resolver_simplex_revisado(prep, variante=var_rev)
        met_tab = "Dos Fases Tabular" if metodo_sel == "Dos Fases Tabular (w_j - c_j y z_j - c_j)" else "M Grande Tabular (aM + b)"
        res_tab = resolver_simplex_tabular(prep, metodo_tab=met_tab)
        res_ds = resolver_dual_simplex(obj_type, c_input, A_input, signos_input, b_input)

        st.session_state["suite_res"] = {
            "prep": prep,
            "res_rev": res_rev,
            "res_tab": res_tab,
            "res_ds": res_ds,
            "orig": (obj_type, c_input, A_input, signos_input, b_input, var_signs_input),
            "metodo_sel": metodo_sel
        }

    if "suite_res" in st.session_state:
        sr = st.session_state["suite_res"]
        prep = sr["prep"]
        res = sr["res_rev"]
        obj_t, c_o, A_o, sig_o, b_o, vs_o = sr["orig"]

        t1, t2, t3, t4, t5 = st.tabs([
            "🔄 Simplex Revisado (Iteración x Iteración)",
            "📊 Tablas Simplex (Estándar / M Grande / 2 Fases)",
            "⚖️ Resultado Final y Modelo Dual",
            "💰 Interpretación Económica (Holguras Complementarias)",
            "🎛️ Dual Simplex y Análisis de Sensibilidad"
        ])

        # --- TAB 1: SIMPLEX REVISADO ---
        with t1:
            st.subheader("Desarrollo Matricial — Método Simplex Revisado (Gym 3, Págs. 45-57)")
            historial = res["historial"]
            ver_uno = st.checkbox("Navegar una iteración a la vez (Slider)", value=False)
            pasos = [historial[st.slider("Iteración:", 1, len(historial), 1) - 1]] if (ver_uno and len(historial) > 1) else historial

            for step in pasos:
                func_letra = "w" if (res.get("necesita_fase1") and step["fase"] == 1) else "z"
                reduc_label = "w_j - c_j" if func_letra == "w" else "z_j - c_j"
                titulo = f"Fase {step['fase']} — Iteración {step['iter']}" if res.get("necesita_fase1") else f"Iteración {step['iter']}"

                with st.expander(f"📌 {titulo}", expanded=True):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.latex(rf"x_B = {str_vec_col_to_latex(step['base_names'])}, \quad x_{{NB}} = {str_vec_col_to_latex(step['nb_names'])}, \quad c_B = {vec_row_to_latex(step['c_B'])}")
                        st.latex(rf"B^{{-1}} = {mat_to_latex(step['B_inv'])}")
                    with c2:
                        st.latex(rf"x_B = B^{{-1}}b = {vec_col_to_latex(step['x_B'])}, \qquad {func_letra} = c_B x_B = {fmt_latex_frac(step['z_val'])}")

                    st.latex(rf"{reduc_label} \text{{ (no básicas)}} = {vec_row_to_latex(step['zj_cj_nb'])}")

                    if step["status"] == "optimo_fase":
                        st.success(f"✅ Óptimo de fase alcanzado ({func_letra} = {fmt_frac(step['z_val'])}).")
                    else:
                        st.markdown(f"👉 **Variable de entrada:** ${step['enter_name']}$")
                        st.latex(
                            rf"y_{{ {step['enter_name']} }} = B^{{-1}} a_{{ {step['enter_name']} }} = {vec_col_to_latex(step['y_vec'])}, \qquad "
                            rf"\theta = \min\left\{{ {', '.join(step['theta_strs'])} \right\}}"
                            + (rf" = {fmt_latex_frac(step['theta_min'])}" if step["status"] == "iterando" else "")
                        )
                        if step["status"] == "no_acotada":
                            st.error("🚨 Solución No Acotada: todos los y_i ≤ 0.")
                        else:
                            st.markdown(f"👉 **Variable de salida:** ${step['leave_name']}$ ($r = {step['leave_row']}$, pivote $= {fmt_latex_frac(step['pivote'])}$)")
                            st.latex(rf"e = {vec_col_to_latex(step['e_col'])}, \quad E = {mat_to_latex(step['E_mat'])}, \quad B^{{-1}}_{{\text{{sig}}}} = E B^{{-1}} = {mat_to_latex(step['B_inv_next'])}")

        # --- TAB 2: SIMPLEX TABULAR ---
        with t2:
            st.subheader("Desarrollo Tabular con Gauss-Jordan (Gym 3)")
            for tb in sr["res_tab"]:
                st.markdown(f"#### {tb['titulo']}")
                all_rows = []
                if "row_w" in tb:
                    all_rows.append(tb["row_w"])
                all_rows.append(tb["row_z"])
                all_rows.extend(tb["rows"])
                df_tb = pd.DataFrame(all_rows, columns=tb["headers"])
                st.table(df_tb)
                st.caption(tb["nota"])

        # --- TAB 3: RESULTADO FINAL Y MODELO DUAL ---
        with t3:
            if res["estado"] == "no_factible":
                st.error(f"❌ Solución No Factible (w = {fmt_frac(res['w_val'])} > 0).")
            elif res["estado"] == "no_acotada":
                st.error("⚠️ Solución No Acotada (z → ±∞).")
            else:
                st.success(f"🏆 Solución Óptima: $z^* = {fmt_frac(res['z_opt'])}$")
                if res["multiple_vars"]:
                    st.warning(f"✨ Soluciones Óptimas Múltiples detectadas (variables no básicas con z_j - c_j = 0: {', '.join(res['multiple_vars'])}).")

                cp, cd = st.columns(2)
                with cp:
                    st.subheader("📘 Primal Óptimo")
                    st.table(pd.DataFrame({
                        "Variable": [f"x_{j+1}" for j in range(len(res["x_orig_opt"]))],
                        "Signo": vs_o,
                        "Valor Óptimo": [fmt_frac(v) for v in res["x_orig_opt"]]
                    }))
                    st.table(pd.DataFrame({
                        "Var. Estándar": res["var_names"],
                        "Estado": ["Básica" if j in res["base_opt"] else "No básica" for j in range(len(res["var_names"]))],
                        "Valor": [fmt_frac(v) for v in res["x_std_opt"]]
                    }))

                with cd:
                    st.subheader("📙 Modelo Dual y Solución Dual (Gym 4, Pág. 7)")
                    dual_obj = "Minimizar" if obj_t == "Maximizar" else "Maximizar"
                    st.markdown(f"**Función Objetivo Dual:** $\\text{{{dual_obj}}} \\; g = {' + '.join([f'({fmt_frac(b_o[i])})y_{i+1}' for i in range(len(b_o))])}$")
                    for j in range(len(c_o)):
                        lhs = " + ".join([f"({fmt_frac(A_o[i][j])})y_{i+1}" for i in range(len(b_o))])
                        rel = ("\\ge" if vs_o[j] == ">= 0" else ("\\le" if vs_o[j] == "<= 0" else "=")) if obj_t == "Maximizar" else ("\\le" if vs_o[j] == ">= 0" else ("\\ge" if vs_o[j] == "<= 0" else "="))
                        st.latex(rf"{lhs} {rel} {fmt_latex_frac(c_o[j])}")

                    y_orig_opt = []
                    y_signs_dual = []
                    for i in range(len(b_o)):
                        yi_v = -res["y_dual_std"][i] if prep["flipped_rows"][i] else res["y_dual_std"][i]
                        y_orig_opt.append(yi_v)
                        if obj_t == "Maximizar":
                            y_signs_dual.append(">= 0" if sig_o[i] == "<=" else ("<= 0" if sig_o[i] == ">=" else "N.R."))
                        else:
                            y_signs_dual.append("<= 0" if sig_o[i] == "<=" else (">= 0" if sig_o[i] == ">=" else "N.R."))

                    st.session_state["y_orig_opt"] = y_orig_opt
                    st.table(pd.DataFrame({
                        "Variable Dual": [f"y_{i+1}" for i in range(len(b_o))],
                        "Signo": y_signs_dual,
                        "Valor Óptimo (y*)": [fmt_frac(v) for v in y_orig_opt]
                    }))
                    g_opt = sum(to_frac(b_o[i]) * y_orig_opt[i] for i in range(len(b_o)))
                    st.info(f"⚖️ **Dualidad Fuerte:** $z^* = {fmt_frac(res['z_opt'])} = g^* = {fmt_frac(g_opt)}$")

        # --- TAB 4: INTERPRETACIÓN ECONÓMICA Y HOLGURAS COMPLEMENTARIAS ---
        with t4:
            if res["estado"] != "optimo":
                st.warning("Requiere solución óptima finita.")
            else:
                y_opt = st.session_state["y_orig_opt"]
                z_star = res["z_opt"]
                st.subheader("1. Contribución a la Función Objetivo Dual ($g = \\sum b_i y_i$)")
                st.table(pd.DataFrame([
                    {
                        "Recurso": f"Recurso {i+1} (b_{i+1} = {fmt_frac(b_o[i])})",
                        "Precio Sombra (y_i*)": fmt_frac(y_opt[i]),
                        "Contribución (b_i · y_i)": fmt_frac(to_frac(b_o[i]) * y_opt[i]),
                        "%": f"{float((to_frac(b_o[i]) * y_opt[i]) / z_star * 100):.2f}%" if z_star != 0 else "0.00%"
                    }
                    for i in range(len(b_o))
                ]))

                st.subheader("2. Precios Sombra ($b_i + 1$ y $b_i - 1$)")
                st.table(pd.DataFrame([
                    {
                        "Recurso": f"Recurso {i+1}",
                        "b_i": fmt_frac(b_o[i]),
                        "y_i*": fmt_frac(y_opt[i]),
                        "z (si b_i + 1)": fmt_frac(z_star + y_opt[i]),
                        "z (si b_i - 1)": fmt_frac(z_star - y_opt[i])
                    }
                    for i in range(len(b_o))
                ]))

                st.subheader("3. Teorema de Holguras Complementarias (Casos a, b, c y d — Gym 4, Pág. 23)")
                thc_r = []
                for i in range(len(b_o)):
                    cons = sum(to_frac(A_o[i][j]) * res["x_orig_opt"][j] for j in range(len(c_o)))
                    holg = abs(to_frac(b_o[i]) - cons)
                    yi = y_opt[i]
                    caso = "Caso a) Ax* - b = 0 ⇒ y* ≠ 0" if (holg == 0 and yi != 0) else ("Caso b) y* = 0 ⇒ |Ax* - b| > 0" if (holg > 0 and yi == 0) else "Degenerado")
                    thc_r.append({"Recurso": f"R{i+1}", "Holgura/Exceso": fmt_frac(holg), "y_i*": fmt_frac(yi), "Implicación T.H.C.": caso})
                st.table(pd.DataFrame(thc_r))

                thc_p = []
                for j in range(len(c_o)):
                    xj = res["x_orig_opt"][j]
                    cj = to_frac(c_o[j])
                    costo_imp = sum(to_frac(A_o[i][j]) * y_opt[i] for i in range(len(b_o)))
                    caso_p = "Caso c) -c^T + A^T y* = 0 ⇒ x* > 0 (Se produce)" if xj != 0 else "Caso d) x* = 0 ⇒ -c^T + A^T y* > 0 (No se produce)"
                    thc_p.append({"Variable": f"x_{j+1}", "x_j*": fmt_frac(xj), "Costo Imputado (A^T y*)_j": fmt_frac(costo_imp), "Ganancia/Costo c_j": fmt_frac(cj), "Implicación T.H.C.": caso_p})
                st.table(pd.DataFrame(thc_p))

        # --- TAB 5: DUAL SIMPLEX Y ANÁLISIS DE SENSIBILIDAD ---
        with t5:
            st.subheader("A) Método Dual Simplex (Gym 4, Sección 4.5)")
            ds = sr["res_ds"]
            if not ds["valido"]:
                st.info(ds["mensaje"])
            else:
                for p_ds in ds["pasos"]:
                    st.markdown(f"**{p_ds['titulo']}**")
                    st.table(pd.DataFrame([p_ds["row_z"]] + p_ds["rows"], columns=p_ds["headers"]))
                    st.caption(p_ds["nota"])

            st.markdown("---")
            st.subheader("B) Simulador de Análisis de Sensibilidad (Cambios en b y c — Gym 4, Pág. 30)")
            if res["estado"] == "optimo":
                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    st.markdown("**1. Cambio en Vector de Recursos ($b_{\\text{nuevo}}$) — ¿Se pierde Factibilidad ($x_B = B^{-1} b_{\\text{nuevo}} \\ge 0$)?**")
                    b_new_list = [
                        st.number_input(f"Nuevo b_{i+1} (actual: {fmt_frac(prep['b_std'][i])})", value=float(prep["b_std"][i]), key=f"sens_b_{i}")
                        for i in range(prep["m"])
                    ]
                    if st.button("Evaluar Factibilidad de b_nuevo"):
                        b_new_f = [to_frac(x) for x in b_new_list]
                        xB_new = mat_vec_mul(res["B_inv_opt"], b_new_f)
                        cB_opt = [prep["c_std"][idx] for idx in res["base_opt"]]
                        z_new = sum(cB_opt[r] * xB_new[r] for r in range(prep["m"]))
                        if all(v >= 0 for v in xB_new):
                            st.success(f"✅ **Mantiene Factibilidad:** La misma base sigue siendo óptima. Nuevo $x_B = {[fmt_frac(v) for v in xB_new]}$, Nuevo $z^* = {fmt_frac(z_new)}$.")
                        else:
                            st.error(f"⚠️ **Se pierde Factibilidad:** $x_B = {[fmt_frac(v) for v in xB_new]}$ tiene componentes negativos. Según la tabla de Gym 4 (pág. 30), se debe aplicar **Método Dual Simplex** para recuperar factibilidad.")

                with col_s2:
                    st.markdown("**2. Cambio en Coeficientes de Costo ($c_{\\text{nuevo}}$) — ¿Se pierde Optimalidad ($z_j - c_j = c_B B^{-1} a_j - c_j$)?**")
                    c_new_list = [
                        st.number_input(f"Nuevo c_{j+1} (actual: {fmt_frac(prep['c_std'][j])})", value=float(prep["c_std"][j]), key=f"sens_c_{j}")
                        for j in range(len(prep["var_names"]))
                    ]
                    if st.button("Evaluar Optimalidad de c_nuevo"):
                        c_new_f = [to_frac(x) for x in c_new_list]
                        cB_new = [c_new_f[idx] for idx in res["base_opt"]]
                        cB_Binv_new = vec_mat_mul(cB_new, res["B_inv_opt"])
                        nb_cols = [j for j in range(len(prep["var_names"])) if j not in res["base_opt"]]
                        rc_new = []
                        for j in nb_cols:
                            col_a = [prep["A_std"][r][j] for r in range(prep["m"])]
                            rc_new.append((prep["var_names"][j], sum(cB_Binv_new[r] * col_a[r] for r in range(prep["m"])) - c_new_f[j]))
                        z_new_c = sum(cB_new[r] * res["x_B_opt"][r] for r in range(prep["m"]))
                        ok_opt = all(v >= 0 for _, v in rc_new) if prep["is_max"] else all(v <= 0 for _, v in rc_new)
                        if ok_opt:
                            st.success(f"✅ **Mantiene Optimalidad:** La solución $x^*$ no cambia. Nuevo $z^* = {fmt_frac(z_new_c)}$.")
                        else:
                            st.error(f"⚠️ **Se pierde Optimalidad:** Nuevos $z_j - c_j = {[(n, fmt_frac(v)) for n, v in rc_new]}$. Según Gym 4 (pág. 30), se continúa iterando con **Método Simplex**.")

# ==============================================================================
# MÓDULO D: GYM 5 (PROGRAMACIÓN DE METAS — PRIORIDADES P_1, P_2, ...)
# ==============================================================================
elif modulo == "🎯 Gym 5: Programación de Metas (Prioridades P_k)":
    st.header("🎯 Gimnasio 5: Programación de Metas (Método Simplex Modificado)")
    st.caption("Resuelve modelos con metas múltiples, prioridades jerárquicas $P_1 \\gg P_2 \\gg \\dots \\gg P_K$ y pesos diferenciales (Gym 5, Págs. 23-29)")

    usar_ej_g5 = st.checkbox("Cargar Ejemplo 15 de Gym 5 (Cámaras 35mm, Pág. 23)", value=True)
    if usar_ej_g5:
        n_m, num_metas, num_est = 2, 5, 0
        def_metas = [
            {"a": [2.0, 4.0], "b": 80.0, "prioridad": 1, "peso_dm": 0.0, "peso_dp": 1.0},
            {"a": [3.0, 3.0], "b": 80.0, "prioridad": 1, "peso_dm": 0.0, "peso_dp": 1.0},
            {"a": [1.0, 0.0], "b": 10.0, "prioridad": 2, "peso_dm": 30.0, "peso_dp": 0.0},
            {"a": [0.0, 1.0], "b": 10.0, "prioridad": 2, "peso_dm": 40.0, "peso_dp": 0.0},
            {"a": [30.0, 40.0], "b": 1200.0, "prioridad": 3, "peso_dm": 1.0, "peso_dp": 0.0},
        ]
        def_est = []
    else:
        c_g5 = st.columns(3)
        n_m = c_g5[0].number_input("Variables de decisión (n):", min_value=1, max_value=8, value=2)
        num_metas = c_g5[1].number_input("Número de metas (m):", min_value=1, max_value=8, value=3)
        num_est = c_g5[2].number_input("Restricciones estructurales (<=):", min_value=0, max_value=6, value=0)
        def_metas = [{"a": [0.0] * n_m, "b": 0.0, "prioridad": i + 1, "peso_dm": 1.0, "peso_dp": 0.0} for i in range(num_metas)]
        def_est = [{"a": [0.0] * n_m, "b": 0.0} for _ in range(num_est)]

    metas_cap = []
    st.subheader("1. Restricciones Meta ($\\sum a_{ij} x_j + d_i^- - d_i^+ = b_i$)")
    for i in range(num_metas):
        cols = st.columns(n_m + 4)
        a_row = [cols[j].number_input(f"M{i+1}: a_{j+1}", value=float(def_metas[i]["a"][j]), key=f"g5_a_{i}_{j}_{usar_ej_g5}") for j in range(n_m)]
        b_val = cols[n_m].number_input(f"Meta b_{i+1}", value=float(def_metas[i]["b"]), key=f"g5_b_{i}_{usar_ej_g5}")
        prio = cols[n_m + 1].number_input(f"Prioridad P_k", min_value=1, max_value=10, value=int(def_metas[i]["prioridad"]), key=f"g5_p_{i}_{usar_ej_g5}")
        wdm = cols[n_m + 2].number_input(f"Peso d_{i+1}⁻", value=float(def_metas[i]["peso_dm"]), key=f"g5_dm_{i}_{usar_ej_g5}")
        wdp = cols[n_m + 3].number_input(f"Peso d_{i+1}⁺", value=float(def_metas[i]["peso_dp"]), key=f"g5_dp_{i}_{usar_ej_g5}")
        metas_cap.append({"a": a_row, "b": b_val, "prioridad": prio, "peso_dm": wdm, "peso_dp": wdp})

    est_cap = []
    if num_est > 0:
        st.subheader("2. Restricciones Estructurales ($\\le$)")
        for k in range(num_est):
            cols_e = st.columns(n_m + 1)
            ae = [cols_e[j].number_input(f"E{k+1}: a_{j+1}", value=float(def_est[k]["a"][j]), key=f"g5_ea_{k}_{j}") for j in range(n_m)]
            be = cols_e[n_m].number_input(f"b_{k+1}", value=float(def_est[k]["b"]), key=f"g5_eb_{k}")
            est_cap.append({"a": ae, "b": be})

    if st.button("🎯 Resolver Programación de Metas", type="primary", use_container_width=True):
        res_g5 = resolver_programacion_metas(n_m, metas_cap, est_cap)
        st.subheader("📊 Tablas del Método Simplex Modificado (Iteración por Iteración)")
        for p_m in res_g5["pasos"]:
            st.markdown(f"**{p_m['titulo']}**")
            df_m = pd.DataFrame(p_m["z_rows"] + p_m["rows"], columns=p_m["headers"])
            st.table(df_m)
            st.caption(p_m["nota"])

        st.subheader("🏆 Solución Eficiente e Interpretación de Cumplimiento de Metas")
        st.table(pd.DataFrame({
            "Variable de Decisión": [f"x_{j+1}" for j in range(n_m)],
            "Valor Eficiente": [fmt_frac(v) for v in res_g5["x_vals"]]
        }))
        st.table(pd.DataFrame(res_g5["resumen_metas"]))