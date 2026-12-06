import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fractions import Fraction

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Solucionador de Optimización Lineal",
    page_icon="📐",
    layout="wide"
)

st.title("📐 Solucionador de Programación Lineal y Optimización")
st.caption("Simplex Estándar · M Grande · Dos Fases · Simplex Revisado · Dualidad · Sensibilidad Completa · Metas")

# ==============================================================================
# UTILIDADES DE FRACCIONES EXACTAS, EXPRESIONES M Y LATEX
# ==============================================================================
def to_frac(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return Fraction(0)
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
    m_c = to_frac(m_coef)
    b_c = to_frac(const_coef)
    if m_c == 0:
        return fmt_frac(b_c)
    m_str = "M" if m_c == 1 else ("-M" if m_c == -1 else f"{fmt_frac(m_c)}M")
    if b_c == 0:
        return m_str
    return f"{m_str} + {fmt_frac(b_c)}" if b_c > 0 else f"{m_str} - {fmt_frac(abs(b_c))}"

def fmt_m_latex(m_coef, const_coef):
    m_c = to_frac(m_coef)
    b_c = to_frac(const_coef)
    if m_c == 0:
        return fmt_latex_frac(b_c)
    m_str = "M" if m_c == 1 else ("-M" if m_c == -1 else f"{fmt_latex_frac(m_c)}M")
    if b_c == 0:
        return m_str
    return f"{m_str} + {fmt_latex_frac(b_c)}" if b_c > 0 else f"{m_str} - {fmt_latex_frac(abs(b_c))}"

def mat_to_latex(M):
    rows = [" & ".join(fmt_latex_frac(x) for x in r) for r in M]
    return r"\begin{pmatrix} " + r" \\ ".join(rows) + r" \end{pmatrix}"

def vec_col_to_latex(v):
    return r"\begin{pmatrix} " + r" \\ ".join(fmt_latex_frac(x) for x in v) + r" \end{pmatrix}"

def vec_row_to_latex(v):
    return r"\begin{pmatrix} " + " & ".join(fmt_latex_frac(x) for x in v) + r" \end{pmatrix}"

def vec_row_m_to_latex(v_pairs):
    return r"\begin{pmatrix} " + " & ".join(fmt_m_latex(m_c, b_c) for m_c, b_c in v_pairs) + r" \end{pmatrix}"

def str_vec_col_to_latex(names):
    return r"\begin{pmatrix} " + r" \\ ".join(names) + r" \end{pmatrix}"

def mat_mul(A, B):
    m, k = len(A), len(A[0])
    n = len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]

def mat_vec_mul(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]

def vec_mat_mul(v, A):
    return [sum(v[i] * A[i][j] for i in range(len(v))) for j in range(len(A[0]))]

def mat_inv_exact(M):
    """Inversa exacta de una matriz cuadrada sobre Fraction (Gauss-Jordan)."""
    n = len(M)
    aug = [list(M[i]) + [Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv_row = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv_row = r
                break
        if piv_row is None:
            return None
        aug[col], aug[piv_row] = aug[piv_row], aug[col]
        piv = aug[col][col]
        aug[col] = [x / piv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]

def render_modelo_latex(obj_type, c_o, A_o, sig_o, b_o, vs_o):
    obj_str = r"\max" if obj_type == "Maximizar" else r"\min"
    terms_z = []
    for j, cj in enumerate(c_o):
        f = to_frac(cj)
        if f == 0 and len(c_o) > 1:
            continue
        sign = "+" if (f >= 0 and terms_z) else ""
        coef_s = "" if f == 1 else ("-" if f == -1 else fmt_latex_frac(f))
        terms_z.append(f"{sign}{coef_s}x_{{{j+1}}}")
    z_line = f"{obj_str} \\; z = " + (" ".join(terms_z) if terms_z else "0")

    cons_lines = []
    for i in range(len(b_o)):
        terms_r = []
        for j, aij in enumerate(A_o[i]):
            f = to_frac(aij)
            if f == 0:
                continue
            sign = "+" if (f >= 0 and terms_r) else ""
            coef_s = "" if f == 1 else ("-" if f == -1 else fmt_latex_frac(f))
            terms_r.append(f"{sign}{coef_s}x_{{{j+1}}}")
        lhs = " ".join(terms_r) if terms_r else "0"
        rel = r"\le" if sig_o[i] == "<=" else (r"\ge" if sig_o[i] == ">=" else "=")
        cons_lines.append(rf"{lhs} &{rel} {fmt_latex_frac(b_o[i])}")

    var_lines = []
    for j, vs in enumerate(vs_o):
        if vs == ">= 0":
            var_lines.append(rf"x_{{{j+1}}} \ge 0")
        elif vs == "<= 0":
            var_lines.append(rf"x_{{{j+1}}} \le 0")
        else:
            var_lines.append(rf"x_{{{j+1}}} \text{{ libre}}")

    latex_block = (
        r"\begin{aligned}" + "\n"
        + z_line + r" \\" + "\n"
        + r"\text{s.a.} \quad " + (r" \\ ".join(cons_lines) if cons_lines else "") + r" \\" + "\n"
        + ", \\; ".join(var_lines)
        + r"\end{aligned}"
    )
    st.latex(latex_block)

# ==============================================================================
# PREPROCESAMIENTO UNIVERSAL DEL MODELO
# ==============================================================================
def preparar_modelo_universal(obj_type, c_orig, A_orig, signos_orig, b_orig, var_signs):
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
        else:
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
        "base_indices": base_indices,
        "var_map": var_map,
        "necesita_artificiales": len(art_indices) > 0
    }

# ==============================================================================
# MOTOR 1A: SIMPLEX REVISADO ESTÁNDAR Y DOS FASES REVISADO
# ==============================================================================
def resolver_simplex_revisado_2fases(prep):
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
        for it in range(1, 80):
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
                "c_B": [(Fraction(0), x) for x in c_B],
                "B_inv": [list(r) for r in B_inv_curr],
                "x_B": list(x_B),
                "z_val": (Fraction(0), z_val),
                "zj_cj_nb": [(Fraction(0), x) for x in zj_cj_nb],
                "status": "iterando"
            }

            if not cand_entrada:
                step_info["status"] = "optimo_fase"
                historial.append(step_info)
                return "optimo", base_idx, B_inv_curr, x_B, z_val

            best_val = min(v for _, v in cand_entrada) if is_max_fase else max(v for _, v in cand_entrada)
            enter_col = min(j for j, v in cand_entrada if v == best_val)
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
    c_f2 = list(c_std)
    A_f2 = [list(r) for r in A_std]
    names_f2 = list(var_names)

    if necesita_art:
        c_f1 = [Fraction(0)] * len(var_names) + [Fraction(1)] * len(art_indices)
        st_f1, base_indices, B_inv, _, w_val = correr_fase_rev(
            1, False, c_f1, A_amp, all_names_amp, base_indices, B_inv
        )
        if w_val > 0:
            return {"estado": "no_factible", "historial": historial, "w_val": w_val, "necesita_fase1": True}

        for r in range(m):
            if base_indices[r] in art_indices:
                reemplazada = False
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
                            reemplazada = True
                            break
                if not reemplazada:
                    idx_art = base_indices[r]
                    while len(c_f2) <= idx_art:
                        c_f2.append(Fraction(0))
                        names_f2.append(all_names_amp[len(names_f2)])
                        for row_idx in range(m):
                            A_f2[row_idx].append(A_amp[row_idx][len(names_f2) - 1])

    st_f2, base_indices, B_inv, x_B_opt, z_opt = correr_fase_rev(
        2 if necesita_art else 1, is_max, c_f2, A_f2, names_f2, base_indices, B_inv
    )
    if st_f2 == "no_acotada":
        return {"estado": "no_acotada", "historial": historial, "necesita_fase1": necesita_art}

    c_B_opt = [c_f2[i] for i in base_indices]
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
        "necesita_fase1": necesita_art,
        "c_f2": c_f2
    }

# ==============================================================================
# MOTOR 1B: MÉTODO DE LA M GRANDE REVISADO SIMBÓLICO (aM + b)
# ==============================================================================
def resolver_m_grande_revisado_simbolico(prep):
    m = prep["m"]
    is_max = prep["is_max"]
    b_std = prep["b_std"]
    var_names = prep["var_names"]
    all_names_amp = prep["all_names_amp"]
    art_indices = prep["art_indices"]
    base_indices = list(prep["base_indices"])
    A_amp = prep["A_amp"]
    c_std = prep["c_std"]

    c_m_vec = [(Fraction(0), c_std[j]) for j in range(len(var_names))]
    for _ in art_indices:
        c_m_vec.append((Fraction(-1) if is_max else Fraction(1), Fraction(0)))

    B_inv = [[Fraction(1) if r == c else Fraction(0) for c in range(m)] for r in range(m)]
    historial = []
    total_cols = len(all_names_amp)

    for it in range(1, 80):
        nb_idx = [j for j in range(total_cols) if j not in base_indices]
        c_B = [c_m_vec[i] for i in base_indices]
        x_B = mat_vec_mul(B_inv, b_std)

        z_m = sum(c_B[r][0] * x_B[r] for r in range(m))
        z_b = sum(c_B[r][1] * x_B[r] for r in range(m))

        cB_m = [x[0] for x in c_B]
        cB_b = [x[1] for x in c_B]
        cB_m_Binv = vec_mat_mul(cB_m, B_inv)
        cB_b_Binv = vec_mat_mul(cB_b, B_inv)

        zj_cj_nb = []
        cand_entrada = []
        for j in nb_idx:
            col_a = [A_amp[r][j] for r in range(m)]
            rc_m = sum(cB_m_Binv[r] * col_a[r] for r in range(m)) - c_m_vec[j][0]
            rc_b = sum(cB_b_Binv[r] * col_a[r] for r in range(m)) - c_m_vec[j][1]
            zj_cj_nb.append((rc_m, rc_b))
            if is_max and (rc_m < 0 or (rc_m == 0 and rc_b < 0)):
                cand_entrada.append((j, (rc_m, rc_b)))
            elif (not is_max) and (rc_m > 0 or (rc_m == 0 and rc_b > 0)):
                cand_entrada.append((j, (rc_m, rc_b)))

        step_info = {
            "fase": 1,
            "iter": it,
            "is_max": is_max,
            "base_names": [all_names_amp[i] for i in base_indices],
            "nb_names": [all_names_amp[j] for j in nb_idx],
            "c_B": c_B,
            "B_inv": [list(r) for r in B_inv],
            "x_B": list(x_B),
            "z_val": (z_m, z_b),
            "zj_cj_nb": zj_cj_nb,
            "status": "iterando"
        }

        if not cand_entrada:
            step_info["status"] = "optimo_fase"
            historial.append(step_info)
            for r, b_col in enumerate(base_indices):
                if b_col in art_indices and x_B[r] > 0:
                    return {"estado": "no_factible", "historial": historial, "w_val": x_B[r], "necesita_fase1": False}
            return {"estado": "optimo", "historial": historial, "z_opt": z_b, "base_opt": base_indices, "B_inv_opt": B_inv, "x_B_opt": x_B}

        best_val = min(v for _, v in cand_entrada) if is_max else max(v for _, v in cand_entrada)
        enter_col = min(j for j, v in cand_entrada if v == best_val)
        step_info["enter_name"] = all_names_amp[enter_col]

        a_enter = [A_amp[r][enter_col] for r in range(m)]
        y_vec = mat_vec_mul(B_inv, a_enter)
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
            return {"estado": "no_acotada", "historial": historial, "necesita_fase1": False}

        min_th = min(th for _, th in thetas)
        tied_rows = [r for r, th in thetas if th == min_th]
        art_tied = [r for r in tied_rows if base_indices[r] in art_indices]
        leave_row = art_tied[0] if art_tied else min(tied_rows, key=lambda r: base_indices[r])

        step_info["theta_min"] = min_th
        step_info["leave_name"] = all_names_amp[base_indices[leave_row]]
        step_info["leave_row"] = leave_row + 1
        step_info["pivote"] = y_vec[leave_row]

        piv = y_vec[leave_row]
        e_col = [(Fraction(1) / piv) if r == leave_row else (-y_vec[r] / piv) for r in range(m)]
        E_mat = [[Fraction(1) if r == c else Fraction(0) for c in range(m)] for r in range(m)]
        for r in range(m):
            E_mat[r][leave_row] = e_col[r]

        B_inv_next = mat_mul(E_mat, B_inv)
        base_next = list(base_indices)
        base_next[leave_row] = enter_col

        step_info["e_col"] = e_col
        step_info["E_mat"] = E_mat
        step_info["B_inv_next"] = B_inv_next
        historial.append(step_info)

        base_indices = base_next
        B_inv = B_inv_next

    return {"estado": "max_iter", "historial": historial}

# ==============================================================================
# MOTOR 2: SIMPLEX TABULAR (ESTÁNDAR, M GRANDE SIMBÓLICA aM+b Y DOS FASES TABULAR)
# ==============================================================================
def resolver_simplex_tabular(prep, metodo_tab="M Grande Tabular (aM + b)"):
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
        row_z = [(Fraction(0), -c_std[j]) for j in range(len(var_names))]
        for _ in art_indices:
            row_z.append((Fraction(1) if is_max else Fraction(-1), Fraction(0)))
        sol_z = (Fraction(0), Fraction(0))

        rows = [list(A_amp[r]) for r in range(m)]
        rhs = list(b_std)

        for r in range(m):
            if base_idx[r] in art_indices:
                factor_m = -row_z[base_idx[r]][0]
                for j in range(n_tot):
                    row_z[j] = (row_z[j][0] + factor_m * rows[r][j], row_z[j][1])
                sol_z = (sol_z[0] + factor_m * rhs[r], sol_z[1])

        for it in range(1, 50):
            cand = []
            for j in range(n_tot):
                if j not in base_idx:
                    cm, cb = row_z[j]
                    if is_max and (cm < 0 or (cm == 0 and cb < 0)):
                        cand.append((j, (cm, cb)))
                    elif (not is_max) and (cm > 0 or (cm == 0 and cb > 0)):
                        cand.append((j, (cm, cb)))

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
                    theta_col_disp.append(f"{fmt_frac(rhs[r])}/{fmt_frac(rows[r][enter_col])} = {fmt_frac(th)}")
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
            theta_col_disp[leave_row] += " ← Sale"

            tablas.append({
                "titulo": f"Tabla {it} — Entra {all_names_amp[enter_col]}, Sale {all_names_amp[base_idx[leave_row]]}",
                "headers": ["Base", "z"] + all_names_amp + ["Sol.", "Razón θ"],
                "row_z": ["z_j - c_j", "1"] + z_display + [sol_z_disp, "—"],
                "rows": [
                    [all_names_amp[base_idx[r]], "0"] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r]), theta_col_disp[r]]
                    for r in range(m)
                ],
                "nota": f"Pivote = {fmt_frac(rows[leave_row][enter_col])}"
            })

            piv = rows[leave_row][enter_col]
            rows[leave_row] = [val / piv for val in rows[leave_row]]
            rhs[leave_row] /= piv

            fm_z, fb_z = row_z[enter_col]
            for j in range(n_tot):
                row_z[j] = (row_z[j][0] - fm_z * rows[leave_row][j], row_z[j][1] - fb_z * rows[leave_row][j])
            sol_z = (sol_z[0] - fm_z * rhs[leave_row], sol_z[1] - fb_z * rhs[leave_row])

            for r in range(m):
                if r != leave_row:
                    factor = rows[r][enter_col]
                    rows[r] = [rows[r][j] - factor * rows[leave_row][j] for j in range(n_tot)]
                    rhs[r] -= factor * rhs[leave_row]

            base_idx[leave_row] = enter_col

    else:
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
                    "nota": "✅ Región factible encontrada (w = 0). Se pasa a Fase II." if sol_w == 0 else "❌ w > 0: Solución No Factible."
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

        if sol_w == 0 and all(b < len(var_names) for b in base_idx):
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
# MOTOR 3: MÉTODO DUAL SIMPLEX
# ==============================================================================
def resolver_dual_simplex(obj_type, c_orig, A_orig, signos_orig, b_orig):
    m_orig = len(A_orig)
    n = len(c_orig)
    is_max = (obj_type == "Maximizar")

    A_ds, b_ds = [], []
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
        else:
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

    opt_inicial = all(row_z[j] >= 0 for j in range(n_tot)) if is_max else all(row_z[j] <= 0 for j in range(n_tot))
    if not opt_inicial:
        return {
            "valido": False,
            "mensaje": "Este modelo no cumple optimalidad dual inicial (z_j - c_j debe ser >= 0 en Maximizar o <= 0 en Minimizar). Usa M Grande o Dos Fases."
        }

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

        min_b = min(val for _, val in neg_rows)
        leave_row = min(r for r, val in neg_rows if val == min_b)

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
                "nota": f"❌ Sale {var_names[base_idx[leave_row]]}, pero todos los y_ij ≥ 0. Solución No Factible."
            })
            return {"valido": True, "estado": "no_factible", "pasos": pasos_ds}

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
# MOTOR 4: PROGRAMACIÓN DE METAS
# ==============================================================================
def resolver_programacion_metas(n_vars, metas_data, estruc_data):
    m_metas = len(metas_data)
    m_est = len(estruc_data)
    m_tot = m_metas + m_est

    var_names = [f"x_{j+1}" for j in range(n_vars)]
    for i in range(m_metas):
        var_names.extend([f"d_{i+1}^-", f"d_{i+1}^+"])

    est_parsed = []
    art_est_cols = []
    for k, est in enumerate(estruc_data):
        a_row = [to_frac(est["a"][j]) for j in range(n_vars)]
        b_val = to_frac(est["b"])
        sg = est.get("signo", "<=")
        if b_val < 0:
            b_val = -b_val
            a_row = [-x for x in a_row]
            sg = ">=" if sg == "<=" else ("<=" if sg == ">=" else "=")
        est_parsed.append({"a": a_row, "b": b_val, "signo": sg})

    extra_names = []
    for k, ep in enumerate(est_parsed):
        if ep["signo"] == "<=":
            extra_names.append(f"s_{k+1}")
        elif ep["signo"] == ">=":
            extra_names.append(f"e_{k+1}")
            extra_names.append(f"a_est_{k+1}")
        else:
            extra_names.append(f"a_est_{k+1}")

    var_names.extend(extra_names)
    n_tot = len(var_names)
    rows = []
    rhs = []
    base_idx = []

    for i, meta in enumerate(metas_data):
        row = [to_frac(meta["a"][j]) for j in range(n_vars)] + [Fraction(0)] * (n_tot - n_vars)
        col_dm = n_vars + 2 * i
        col_dp = n_vars + 2 * i + 1
        row[col_dm] = Fraction(1)
        row[col_dp] = Fraction(-1)
        rows.append(row)
        rhs.append(to_frac(meta["b"]))
        base_idx.append(col_dm)

    cursor = n_vars + 2 * m_metas
    for k, ep in enumerate(est_parsed):
        row = ep["a"] + [Fraction(0)] * (n_tot - n_vars)
        if ep["signo"] == "<=":
            row[cursor] = Fraction(1)
            base_idx.append(cursor)
            cursor += 1
        elif ep["signo"] == ">=":
            row[cursor] = Fraction(-1)
            row[cursor + 1] = Fraction(1)
            base_idx.append(cursor + 1)
            art_est_cols.append(cursor + 1)
            cursor += 2
        else:
            row[cursor] = Fraction(1)
            base_idx.append(cursor)
            art_est_cols.append(cursor)
            cursor += 1
        rows.append(row)
        rhs.append(ep["b"])

    offset_p = 1 if art_est_cols else 0
    max_p = max(meta["prioridad"] for meta in metas_data) + offset_p
    z_rows = [[Fraction(0)] * n_tot for _ in range(max_p)]
    z_rhs = [Fraction(0)] * max_p

    if art_est_cols:
        for col_a in art_est_cols:
            z_rows[0][col_a] -= Fraction(1)

    for i, meta in enumerate(metas_data):
        pk = meta["prioridad"] - 1 + offset_p
        col_dm = n_vars + 2 * i
        col_dp = n_vars + 2 * i + 1
        z_rows[pk][col_dm] -= to_frac(meta["peso_dm"])
        z_rows[pk][col_dp] -= to_frac(meta["peso_dp"])

    for r in range(m_tot):
        col_b = base_idx[r]
        for pk in range(max_p):
            if z_rows[pk][col_b] != 0:
                fac = -z_rows[pk][col_b]
                for j in range(n_tot):
                    z_rows[pk][j] += fac * rows[r][j]
                z_rhs[pk] += fac * rhs[r]

    pasos_metas = []
    k = 0
    iter_global = 0
    while k < max_p and iter_global < 60:
        iter_global += 1
        if z_rhs[k] == 0:
            k += 1
            continue

        cand = []
        for j in range(n_tot):
            if j not in base_idx and z_rows[k][j] > 0:
                if not any(z_rows[prev][j] < 0 for prev in range(k)):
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

        p_labels = [f"P_{p + (0 if offset_p else 1)}(z_j - c_j)" for p in range(max_p)]
        pasos_metas.append({
            "titulo": f"Iteración {iter_global} — Entra {var_names[enter_col]}, Sale {var_names[base_idx[leave_row]]}",
            "headers": ["Base"] + var_names + ["Sol."],
            "z_rows": [[p_labels[p]] + [fmt_frac(x) for x in z_rows[p]] + [fmt_frac(z_rhs[p])] for p in range(max_p)],
            "rows": [[var_names[base_idx[r]]] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r])] for r in range(m_tot)],
            "nota": f"Pivote = {fmt_frac(rows[leave_row][enter_col])}"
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

    p_labels = [f"P_{p + (0 if offset_p else 1)}(z_j - c_j)" for p in range(max_p)]
    pasos_metas.append({
        "titulo": "Tabla Final de Programación de Metas",
        "headers": ["Base"] + var_names + ["Sol."],
        "z_rows": [[p_labels[p]] + [fmt_frac(x) for x in z_rows[p]] + [fmt_frac(z_rhs[p])] for p in range(max_p)],
        "rows": [[var_names[base_idx[r]]] + [fmt_frac(rows[r][j]) for j in range(n_tot)] + [fmt_frac(rhs[r])] for r in range(m_tot)],
        "nota": "✅ Optimización por prioridades finalizada."
    })

    sol_vars = [Fraction(0)] * n_tot
    for r, col_b in enumerate(base_idx):
        sol_vars[col_b] = rhs[r]

    infactible_est = any(sol_vars[col_a] > 0 for col_a in art_est_cols)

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
            "Detalle": detalle
        })

    return {
        "pasos": pasos_metas,
        "x_vals": sol_vars[:n_vars],
        "resumen_metas": resumen_metas,
        "infactible_est": infactible_est
    }

# ==============================================================================
# HELPER PARA MOSTRAR NUEVA SOLUCIÓN ÓPTIMA EN SENSIBILIDAD
# ==============================================================================
def mostrar_reoptimizacion(obj_t, c_new, A_new, sig_new, b_new, vs_new, titulo_caso):
    prep_n = preparar_modelo_universal(obj_t, c_new, A_new, sig_new, b_new, vs_new)
    res_n = resolver_simplex_revisado_2fases(prep_n)
    st.markdown(f"#### 🔄 Re-optimización Automática ({titulo_caso})")
    if res_n["estado"] == "no_factible":
        st.error("❌ Con esta modificación el modelo se vuelve **No Factible**.")
    elif res_n["estado"] == "no_acotada":
        st.error("⚠️ Con esta modificación el modelo se vuelve **No Acotado**.")
    else:
        st.success(f"🏆 **Nueva Solución Óptima:** $z^*_{{nueva}} = {fmt_frac(res_n['z_opt'])}$")
        df_new_sol = pd.DataFrame({
            "Variable": [f"x_{j+1}" for j in range(len(res_n["x_orig_opt"]))],
            "Nuevo Valor Óptimo": [fmt_frac(v) for v in res_n["x_orig_opt"]]
        })
        st.table(df_new_sol)

# ==============================================================================
# ESTADO INICIAL PERSONALIZABLE POR EL USUARIO
# ==============================================================================
if "pl_cfg" not in st.session_state:
    st.session_state["pl_cfg"] = {
        "obj": "Maximizar",
        "n": 3,
        "m": 3,
        "c": [3.0, 2.0, 5.0],
        "A": [[1.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 4.0, 0.0]],
        "s": ["<=", "<=", "<="],
        "b": [430.0, 460.0, 420.0],
        "vs": [">= 0", ">= 0", ">= 0"],
        "tag": "init"
    }

if "metas_cfg" not in st.session_state:
    st.session_state["metas_cfg"] = {
        "n": 2,
        "num_metas": 3,
        "num_est": 0,
        "metas": [
            {"a": [2.0, 4.0], "b": 80.0, "prioridad": 1, "peso_dm": 0.0, "peso_dp": 1.0},
            {"a": [1.0, 0.0], "b": 10.0, "prioridad": 2, "peso_dm": 30.0, "peso_dp": 0.0},
            {"a": [30.0, 40.0], "b": 1200.0, "prioridad": 3, "peso_dm": 1.0, "peso_dp": 0.0},
        ],
        "est": [],
        "tag": "init"
    }

# ==============================================================================
# MENÚ PRINCIPAL
# ==============================================================================
with st.sidebar:
    st.header("🧭 Métodos Disponibles")
    seccion = st.radio(
        "Elige el módulo de trabajo:",
        [
            "📐 Simplex (Estándar, M Grande, 2 Fases, Revisado)",
            "⚖️ Dualidad, Dual Simplex y Sensibilidad",
            "🎯 Programación de Metas",
            "📊 Método Gráfico (2 Variables)"
        ]
    )

# ==============================================================================
# SECCIÓN 1 Y 2: SIMPLEX, M GRANDE, DOS FASES, REVISADO, DUALIDAD Y SENSIBILIDAD
# ==============================================================================
if seccion in ["📐 Simplex (Estándar, M Grande, 2 Fases, Revisado)", "⚖️ Dualidad, Dual Simplex y Sensibilidad"]:
    with st.sidebar:
        st.markdown("---")
        st.subheader("⚡ Cargar Plantilla Rápida (Opcional)")
        preset_sel = st.selectbox(
            "Selecciona una plantilla:",
            [
                "Simplex Estándar (Max, 3 var)",
                "M Grande (Igualdades y >=)",
                "Dos Fases (<= y >=)",
                "Recipientes de Vidrio (T.H.C.)",
                "Minimización Dual Simplex (>=)",
                "Caso No Acotado",
                "Caso No Factible",
                "Caso Soluciones Múltiples",
                "Limpiar en Ceros"
            ]
        )
        if st.button("📥 Aplicar Plantilla"):
            presets_map = {
                "Simplex Estándar (Max, 3 var)": ("Maximizar", 3, 3, [3.0, 2.0, 5.0], [[1.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 4.0, 0.0]], ["<=", "<=", "<="], [430.0, 460.0, 420.0], [">= 0"] * 3),
                "M Grande (Igualdades y >=)": ("Maximizar", 2, 3, [4.0, 1.0], [[3.0, 1.0], [4.0, 3.0], [1.0, 2.0]], ["=", ">=", "<="], [3.0, 6.0, 4.0], [">= 0"] * 2),
                "Dos Fases (<= y >=)": ("Maximizar", 2, 3, [3.0, 5.0], [[1.0, 0.0], [0.0, 1.0], [3.0, 2.0]], ["<=", "<=", ">="], [4.0, 6.0, 18.0], [">= 0"] * 2),
                "Recipientes de Vidrio (T.H.C.)": ("Maximizar", 4, 3, [6.0, 10.0, 9.0, 20.0], [[4.0, 9.0, 7.0, 10.0], [1.0, 1.0, 3.0, 40.0], [3.0, 4.0, 2.0, 1.0]], ["<=", "<=", "<="], [600.0, 400.0, 500.0], [">= 0"] * 4),
                "Minimización Dual Simplex (>=)": ("Minimizar", 2, 3, [2.0, 1.0], [[3.0, 1.0], [4.0, 3.0], [1.0, 2.0]], [">=", ">=", ">="], [3.0, 6.0, 3.0], [">= 0"] * 2),
                "Caso No Acotado": ("Maximizar", 2, 2, [-2.0, 6.0], [[1.0, 1.0], [-1.0, 1.0]], [">=", "<="], [2.0, 1.0], [">= 0"] * 2),
                "Caso No Factible": ("Maximizar", 2, 2, [2.0, 3.0], [[1.0, 1.0], [1.0, 1.0]], [">=", "<="], [5.0, 2.0], [">= 0"] * 2),
                "Caso Soluciones Múltiples": ("Maximizar", 2, 3, [3.0, 2.0], [[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]], ["<=", "<=", "<="], [4.0, 12.0, 18.0], [">= 0"] * 2),
                "Limpiar en Ceros": ("Maximizar", 2, 2, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], ["<=", "<="], [0.0, 0.0], [">= 0", ">= 0"]),
            }
            p_obj, p_n, p_m, p_c, p_A, p_s, p_b, p_vs = presets_map[preset_sel]
            st.session_state["pl_cfg"] = {
                "obj": p_obj, "n": p_n, "m": p_m, "c": p_c, "A": p_A, "s": p_s, "b": p_b, "vs": p_vs,
                "tag": f"{preset_sel}_{np.random.randint(10000)}"
            }
            st.rerun()

    cfg = st.session_state["pl_cfg"]

    st.subheader("1️⃣ Configura las Dimensiones y Captura tu Modelo")
    c_cfg = st.columns(4)
    obj_type = c_cfg[0].selectbox("Tipo de Optimización:", ["Maximizar", "Minimizar"], index=0 if cfg["obj"] == "Maximizar" else 1)
    n_vars = c_cfg[1].number_input("Número de variables (n):", min_value=1, max_value=15, value=int(cfg["n"]), step=1)
    m_cons = c_cfg[2].number_input("Número de restricciones (m):", min_value=1, max_value=15, value=int(cfg["m"]), step=1)
    metodo_vista = c_cfg[3].selectbox(
        "Método de Solución:",
        [
            "Método Simplex Revisado (Matricial)",
            "Método de la M Grande Revisado (Matricial aM + b)",
            "Método de la M Grande (Tabular aM + b)",
            "Método de las Dos Fases (Tabular)",
            "Método Simplex Estándar (Normal)",
            "Método Dual Simplex"
        ]
    )

    col_in1, col_in2 = st.columns([1.25, 1])

    with col_in1:
        st.markdown("**Función Objetivo y Condición de Signo de cada Variable:**")
        df_vars_init = pd.DataFrame({
            "Variable": [f"x_{j+1}" for j in range(n_vars)],
            "Coeficiente c_j": [float(cfg["c"][j]) if j < len(cfg["c"]) else 0.0 for j in range(n_vars)],
            "Condición de signo": [cfg["vs"][j] if j < len(cfg["vs"]) else ">= 0" for j in range(n_vars)]
        })
        df_vars_edit = st.data_editor(
            df_vars_init,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Variable": st.column_config.TextColumn(disabled=True),
                "Coeficiente c_j": st.column_config.NumberColumn(format="%.4f"),
                "Condición de signo": st.column_config.SelectboxColumn(options=[">= 0", "<= 0", "No restringida"], required=True)
            },
            key=f"ed_vars_{cfg['tag']}_{n_vars}"
        )

        st.markdown("**Restricciones Tecnológicas ($Ax \\; (\\le, \\ge, =) \\; b$):**")
        cons_dict = {}
        for j in range(n_vars):
            cons_dict[f"x_{j+1}"] = [
                float(cfg["A"][i][j]) if (i < len(cfg["A"]) and j < len(cfg["A"][i])) else 0.0
                for i in range(m_cons)
            ]
        cons_dict["Signo"] = [cfg["s"][i] if i < len(cfg["s"]) else "<=" for i in range(m_cons)]
        cons_dict["Recurso (b_i)"] = [float(cfg["b"][i]) if i < len(cfg["b"]) else 0.0 for i in range(m_cons)]

        df_cons_init = pd.DataFrame(cons_dict)
        col_cfg_cons = {f"x_{j+1}": st.column_config.NumberColumn(format="%.4f") for j in range(n_vars)}
        col_cfg_cons["Signo"] = st.column_config.SelectboxColumn(options=["<=", ">=", "="], required=True)
        col_cfg_cons["Recurso (b_i)"] = st.column_config.NumberColumn(format="%.4f")

        df_cons_edit = st.data_editor(
            df_cons_init,
            hide_index=True,
            use_container_width=True,
            column_config=col_cfg_cons,
            key=f"ed_cons_{cfg['tag']}_{n_vars}_{m_cons}"
        )

    c_input = df_vars_edit["Coeficiente c_j"].tolist()
    var_signs_input = df_vars_edit["Condición de signo"].tolist()
    A_input = [[df_cons_edit.loc[i, f"x_{j+1}"] for j in range(n_vars)] for i in range(m_cons)]
    signos_input = df_cons_edit["Signo"].tolist()
    b_input = df_cons_edit["Recurso (b_i)"].tolist()

    with col_in2:
        st.markdown("**Vista Previa Matemática del Modelo:**")
        render_modelo_latex(obj_type, c_input, A_input, signos_input, b_input, var_signs_input)

    if st.button("🚀 Resolver Modelo Paso a Paso", type="primary", use_container_width=True):
        prep = preparar_modelo_universal(obj_type, c_input, A_input, signos_input, b_input, var_signs_input)
        res_2f = resolver_simplex_revisado_2fases(prep)
        res_mgr = resolver_m_grande_revisado_simbolico(prep)

        met_tab = "Dos Fases Tabular" if metodo_vista == "Método de las Dos Fases (Tabular)" else "M Grande Tabular (aM + b)"
        res_tab = resolver_simplex_tabular(prep, metodo_tab=met_tab)
        res_ds = resolver_dual_simplex(obj_type, c_input, A_input, signos_input, b_input)

        st.session_state["suite_res"] = {
            "prep": prep,
            "res_2f": res_2f,
            "res_mgr": res_mgr,
            "res_tab": res_tab,
            "res_ds": res_ds,
            "metodo_elegido": metodo_vista,
            "orig": (obj_type, c_input, A_input, signos_input, b_input, var_signs_input)
        }

    if "suite_res" in st.session_state:
        sr = st.session_state["suite_res"]
        prep = sr["prep"]
        res = sr["res_2f"]
        obj_t, c_o, A_o, sig_o, b_o, vs_o = sr["orig"]
        m_elegido = sr["metodo_elegido"]

        if m_elegido == "Método Simplex Estándar (Normal)" and prep["necesita_artificiales"]:
            st.warning("⚠️ Este modelo tiene restricciones ≥, = o b_i < 0 (el origen no pertenece a la región factible), por lo que requiere variables artificiales. Se muestran los resultados con **M Grande** y **Dos Fases**.")

        st.markdown("---")
        t1, t2, t3, t4, t5 = st.tabs([
            "🔄 Simplex Revisado (Matricial Paso a Paso)",
            "📊 Tablas Simplex",
            "⚖️ Resultado Final y Modelo Dual",
            "💰 Interpretación Económica (T.H.C.)",
            "🎛️ Sensibilidad Completa y Dual Simplex"
        ])

        # ----------------------------------------------------------------------
        # TAB 1: SIMPLEX REVISADO
        # ----------------------------------------------------------------------
        with t1:
            usar_mgr_vista = "M Grande" in m_elegido
            tipo_rev_radio = st.radio(
                "Variante matricial:",
                ["Método Simplex Revisado (Estándar / Dos Fases)", "Método de la M Grande Revisado (Simbólico aM + b)"],
                index=1 if usar_mgr_vista else 0,
                horizontal=True
            )
            datos_rev = sr["res_mgr"] if "M Grande" in tipo_rev_radio else sr["res_2f"]
            historial = datos_rev["historial"]

            ver_uno = st.checkbox("Navegar una iteración a la vez", value=False)
            pasos = [historial[st.slider("Selecciona iteración:", 1, len(historial), 1) - 1]] if (ver_uno and len(historial) > 1) else historial

            for step in pasos:
                es_2f_fase1 = ("Dos Fases" in tipo_rev_radio and datos_rev.get("necesita_fase1") and step["fase"] == 1)
                func_letra = "w" if es_2f_fase1 else "z"
                reduc_label = "w_j - c_j" if func_letra == "w" else "z_j - c_j"
                titulo = f"Fase {step['fase']} — Iteración {step['iter']}" if ("Dos Fases" in tipo_rev_radio and datos_rev.get("necesita_fase1")) else f"Iteración {step['iter']}"

                with st.expander(f"📌 {titulo}", expanded=True):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**1. Base actual y Matriz Inversa $B^{-1}$:**")
                        st.latex(rf"x_B = {str_vec_col_to_latex(step['base_names'])}, \quad x_{{NB}} = {str_vec_col_to_latex(step['nb_names'])}, \quad c_B = {vec_row_m_to_latex(step['c_B'])}")
                        st.latex(rf"B^{{-1}} = {mat_to_latex(step['B_inv'])}")
                    with c2:
                        st.markdown(f"**2. Solución Básica Actual ($x_B = B^{{-1}}b$):**")
                        st.latex(rf"x_B = {vec_col_to_latex(step['x_B'])}, \qquad {func_letra} = c_B x_B = {fmt_m_latex(*step['z_val'])}")

                    st.markdown(f"**3. Criterio de Variable de Entrada (${reduc_label} = c_B B^{{-1}} a_j - c_j$):**")
                    st.latex(rf"{reduc_label} \text{{ (para }} {', '.join(step['nb_names'])} \text{{)}} = {vec_row_m_to_latex(step['zj_cj_nb'])}")

                    if step["status"] == "optimo_fase":
                        st.success(f"✅ Criterio de optimalidad alcanzado (${func_letra} = {fmt_m_expr(*step['z_val'])}$).")
                    else:
                        st.markdown(f"**4. Variable de Entrada y Cálculo de Salida:** Entra **${step['enter_name']}$**")
                        st.latex(
                            rf"y_{{ {step['enter_name']} }} = B^{{-1}} a_{{ {step['enter_name']} }} = {vec_col_to_latex(step['y_vec'])}, \qquad "
                            rf"\theta = \min\left\{{ {', '.join(step['theta_strs'])} \right\}}"
                            + (rf" = {fmt_latex_frac(step['theta_min'])}" if step["status"] == "iterando" else "")
                        )
                        if step["status"] == "no_acotada":
                            st.error("🚨 Solución No Acotada: existe variable de entrada pero todos los $y_i \\le 0$.")
                        else:
                            st.markdown(f"**5. Actualización ($B^{{-1}}_{{\\text{{sig}}}} = E B^{{-1}}$):** Sale **${step['leave_name']}$** ($r = {step['leave_row']}$, pivote $= {fmt_latex_frac(step['pivote'])}$)")
                            st.latex(rf"e = {vec_col_to_latex(step['e_col'])}, \quad E = {mat_to_latex(step['E_mat'])}, \quad B^{{-1}}_{{\text{{sig}}}} = {mat_to_latex(step['B_inv_next'])}")

        # ----------------------------------------------------------------------
        # TAB 2: TABLAS SIMPLEX
        # ----------------------------------------------------------------------
        with t2:
            st.subheader("Desarrollo Tabular (Eliminación de Gauss-Jordan)")
            for tb in sr["res_tab"]:
                st.markdown(f"**{tb['titulo']}**")
                all_rows = ([tb["row_w"]] if "row_w" in tb else []) + [tb["row_z"]] + tb["rows"]
                st.table(pd.DataFrame(all_rows, columns=tb["headers"]))
                st.caption(tb["nota"])

        # ----------------------------------------------------------------------
        # TAB 3: RESULTADO FINAL Y MODELO DUAL
        # ----------------------------------------------------------------------
        with t3:
            if res["estado"] == "no_factible":
                st.error(f"❌ Solución No Factible: al terminar queda una variable artificial positiva ($w = {fmt_frac(res['w_val'])} > 0$).")
            elif res["estado"] == "no_acotada":
                st.error("⚠️ Solución No Acotada: la función objetivo crece/decrece sin límite.")
            else:
                st.success(f"🏆 Solución Óptima: $z^* = {fmt_frac(res['z_opt'])}$")
                if res["multiple_vars"]:
                    st.warning(f"✨ Soluciones Óptimas Múltiples: variables no básicas con $z_j - c_j = 0$: {', '.join(res['multiple_vars'])}.")

                cp, cd = st.columns(2)
                with cp:
                    st.subheader("📘 Solución Óptima Primal")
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
                    st.subheader("📙 Modelo Dual y Solución Dual")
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

        # ----------------------------------------------------------------------
        # TAB 4: INTERPRETACIÓN ECONÓMICA (TEOREMA DE HOLGURAS COMPLEMENTARIAS)
        # ----------------------------------------------------------------------
        with t4:
            if res["estado"] != "optimo":
                st.warning("Se requiere una solución óptima finita para el análisis económico.")
            else:
                y_opt = st.session_state["y_orig_opt"]
                z_star = res["z_opt"]
                st.subheader("1. Contribución por Recurso ($g = \\sum b_i y_i$)")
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

                st.subheader("3. Teorema de Holguras Complementarias")
                thc_r = []
                for i in range(len(b_o)):
                    cons = sum(to_frac(A_o[i][j]) * res["x_orig_opt"][j] for j in range(len(c_o)))
                    holg = abs(to_frac(b_o[i]) - cons)
                    yi = y_opt[i]
                    caso = "Caso a) Ax* - b = 0 ⇒ y* ≠ 0 (Recurso agotado)" if (holg == 0 and yi != 0) else ("Caso b) y* = 0 ⇒ |Ax* - b| > 0 (Recurso sobrante)" if (holg > 0 and yi == 0) else "Degenerado")
                    thc_r.append({"Recurso": f"R{i+1}", "Holgura/Exceso": fmt_frac(holg), "y_i*": fmt_frac(yi), "Implicación T.H.C.": caso})
                st.table(pd.DataFrame(thc_r))

                thc_p = []
                for j in range(len(c_o)):
                    xj = res["x_orig_opt"][j]
                    cj = to_frac(c_o[j])
                    costo_imp = sum(to_frac(A_o[i][j]) * y_opt[i] for i in range(len(b_o)))
                    caso_p = "Caso c) -c^T + A^T y* = 0 ⇒ x* > 0 (Se produce)" if xj != 0 else "Caso d) x* = 0 ⇒ -c^T + A^T y* > 0 (No conviene producir)"
                    thc_p.append({"Variable": f"x_{j+1}", "x_j*": fmt_frac(xj), "Costo Imputado (A^T y*)_j": fmt_frac(costo_imp), "Ganancia/Costo c_j": fmt_frac(cj), "Implicación T.H.C.": caso_p})
                st.table(pd.DataFrame(thc_p))

        # ----------------------------------------------------------------------
        # TAB 5: ANÁLISIS DE SENSIBILIDAD COMPLETO + DUAL SIMPLEX
        # ----------------------------------------------------------------------
        with t5:
            st.subheader("🎛️ Análisis de Sensibilidad y Re-optimización (Todos los Casos)")
            if res["estado"] != "optimo":
                st.warning("Para realizar análisis de sensibilidad el modelo base debe tener una solución óptima finita.")
            else:
                caso_sens = st.selectbox(
                    "Selecciona el cambio post-óptimo a evaluar:",
                    [
                        "1. Cambios en el Vector de Recursos (b)",
                        "2. Cambios en los Coeficientes de Costo (c_j / c_B)",
                        "3. Cambios en los Coeficientes Tecnológicos (Matriz A)",
                        "4. Agregar una Nueva Variable (x_{n+1})",
                        "5. Agregar una Nueva Restricción",
                        "6. Ver Procedimiento del Método Dual Simplex"
                    ]
                )

                # CASO 1: CAMBIOS EN b
                if caso_sens == "1. Cambios en el Vector de Recursos (b)":
                    st.markdown("**Fórmula:** $x_B = B^{-1} b_{\\text{nuevo}}, \\quad z = c_B B^{-1} b_{\\text{nuevo}}$. Se verifica Factibilidad ($x_B \\ge 0$).")
                    cols_sb = st.columns(len(b_o))
                    b_new_orig = [
                        cols_sb[i].number_input(f"Nuevo b_{i+1} (actual: {fmt_frac(b_o[i])})", value=float(b_o[i]), key=f"sens_b_{i}")
                        for i in range(len(b_o))
                    ]
                    if st.button("Evaluar Cambio en b y Recalcular Óptimo", type="primary"):
                        b_new_std = [(-to_frac(b_new_orig[i]) if prep["flipped_rows"][i] else to_frac(b_new_orig[i])) for i in range(prep["m"])]
                        xB_new = mat_vec_mul(res["B_inv_opt"], b_new_std)
                        cB_opt = [res["c_f2"][idx] for idx in res["base_opt"]]
                        z_new = sum(cB_opt[r] * xB_new[r] for r in range(prep["m"]))
                        st.latex(rf"x_B = B^{{-1}} b_{{nuevo}} = {mat_to_latex(res['B_inv_opt'])} {vec_col_to_latex(b_new_std)} = {vec_col_to_latex(xB_new)}")
                        if all(v >= 0 for v in xB_new):
                            st.success(f"✅ **Se mantiene la Factibilidad (la base óptima no cambia):** Nuevo $z^* = {fmt_frac(z_new)}$.")
                            mostrar_reoptimizacion(obj_t, c_o, A_o, sig_o, b_new_orig, vs_o, "Cambio en b")
                        else:
                            st.warning("⚠️ **Se pierde Factibilidad ($x_B$ tiene componentes negativos):** Se aplica **Dual Simplex** para recuperar factibilidad.")
                            mostrar_reoptimizacion(obj_t, c_o, A_o, sig_o, b_new_orig, vs_o, "Cambio en b (Re-optimizado)")

                # CASO 2: CAMBIOS EN c
                elif caso_sens == "2. Cambios en los Coeficientes de Costo (c_j / c_B)":
                    st.markdown("**Fórmula:** $z_j - c_j = c_B B^{-1} a_j - c_j$. Se verifica Optimalidad.")
                    cols_sc = st.columns(len(c_o))
                    c_new_orig = [
                        cols_sc[j].number_input(f"Nuevo c_{j+1} (actual: {fmt_frac(c_o[j])})", value=float(c_o[j]), key=f"sens_c_{j}")
                        for j in range(len(c_o))
                    ]
                    if st.button("Evaluar Cambio en c y Recalcular Óptimo", type="primary"):
                        prep_temp = preparar_modelo_universal(obj_t, c_new_orig, A_o, sig_o, b_o, vs_o)
                        c_new_std = prep_temp["c_std"]
                        cB_new = [c_new_std[idx] if idx < len(c_new_std) else Fraction(0) for idx in res["base_opt"]]
                        cB_Binv_new = vec_mat_mul(cB_new, res["B_inv_opt"])
                        nb_cols = [j for j in range(len(prep["var_names"])) if j not in res["base_opt"]]
                        rc_new = []
                        for j in nb_cols:
                            col_a = [prep["A_std"][r][j] for r in range(prep["m"])]
                            rc_new.append((prep["var_names"][j], sum(cB_Binv_new[r] * col_a[r] for r in range(prep["m"])) - c_new_std[j]))
                        z_new_c = sum(cB_new[r] * res["x_B_opt"][r] for r in range(prep["m"]))
                        ok_opt = all(v >= 0 for _, v in rc_new) if prep["is_max"] else all(v <= 0 for _, v in rc_new)

                        st.markdown("**Nuevos costos reducidos ($z_j - c_j$ de variables no básicas):** " + ", ".join([f"${n}: {fmt_frac(v)}$" for n, v in rc_new]))
                        if ok_opt:
                            st.success(f"✅ **Se mantiene la Optimalidad:** Las variables $x^*$ no cambian, Nuevo $z^* = {fmt_frac(z_new_c)}$.")
                        else:
                            st.warning("⚠️ **Se pierde Optimalidad:** Se continúa iterando con el Método Simplex desde la tabla actual.")
                            mostrar_reoptimizacion(obj_t, c_new_orig, A_o, sig_o, b_o, vs_o, "Cambio en c (Re-optimizado)")

                # CASO 3: CAMBIOS EN MATRIZ A
                elif caso_sens == "3. Cambios en los Coeficientes Tecnológicos (Matriz A)":
                    st.markdown("**Regla:** Si cambia una columna **no básica** $a_j$, se verifica optimalidad ($z_j - c_j = c_B B^{-1} a_j - c_j$). Si cambia una columna **básica**, cambia $B \\to B^{-1}_{\\text{nueva}}$ y pueden afectarse optimalidad, factibilidad o ambas.")
                    df_A_sens = pd.DataFrame(
                        {f"x_{j+1}": [float(A_o[i][j]) for i in range(len(b_o))] for j in range(len(c_o))}
                    )
                    df_A_sens_edit = st.data_editor(df_A_sens, hide_index=True, use_container_width=True, key="ed_sens_A")
                    if st.button("Evaluar Cambio en Matriz A y Recalcular Óptimo", type="primary"):
                        A_new_orig = [[df_A_sens_edit.loc[i, f"x_{j+1}"] for j in range(len(c_o))] for i in range(len(b_o))]
                        mostrar_reoptimizacion(obj_t, c_o, A_new_orig, sig_o, b_o, vs_o, "Cambio en Coeficientes Tecnológicos A")

                # CASO 4: AGREGAR NUEVA VARIABLE
                elif caso_sens == "4. Agregar una Nueva Variable (x_{n+1})":
                    st.markdown("**Fórmula:** Se calcula $z_{\\text{nueva}} - c_{\\text{nueva}} = c_B B^{-1} a_{\\text{nueva}} - c_{\\text{nueva}}$. Si mejora la función objetivo, la nueva variable entra a la base.")
                    c_nv = st.number_input(f"Costo/Utilidad de la nueva variable (c_{len(c_o)+1}):", value=0.0, key="nv_c")
                    vs_nv = st.selectbox("Condición de signo de la nueva variable:", [">= 0", "<= 0", "No restringida"], key="nv_vs")
                    cols_nv = st.columns(len(b_o))
                    a_nv = [cols_nv[i].number_input(f"Consumo en R{i+1} (a_{i+1},{len(c_o)+1}):", value=0.0, key=f"nv_a_{i}") for i in range(len(b_o))]

                    if st.button("Evaluar Nueva Variable y Recalcular Óptimo", type="primary"):
                        a_nv_std = [(-to_frac(a_nv[i]) if prep["flipped_rows"][i] else to_frac(a_nv[i])) for i in range(prep["m"])]
                        c_nv_f = to_frac(c_nv)
                        if vs_nv == "<= 0":
                            a_nv_std = [-x for x in a_nv_std]
                            c_nv_f = -c_nv_f
                        cB_opt = [res["c_f2"][idx] for idx in res["base_opt"]]
                        cB_Binv = vec_mat_mul(cB_opt, res["B_inv_opt"])
                        rc_nv = sum(cB_Binv[r] * a_nv_std[r] for r in range(prep["m"])) - c_nv_f

                        st.latex(rf"z_{{{len(c_o)+1}}} - c_{{{len(c_o)+1}}} = c_B B^{{-1}} a_{{{len(c_o)+1}}} - c_{{{len(c_o)+1}}} = {fmt_latex_frac(rc_nv)}")

                        entra_nv = (prep["is_max"] and rc_nv < 0) or ((not prep["is_max"]) and rc_nv > 0)
                        if not entra_nv and vs_nv != "No restringida":
                            st.success(f"✅ **No conviene producir/activar $x_{{{len(c_o)+1}}}$:** Se mantiene la optimalidad ($x_{{{len(c_o)+1}}}^* = 0$, $z^* = {fmt_frac(res['z_opt'])}$).")
                        else:
                            st.warning(f"👉 **La nueva variable $x_{{{len(c_o)+1}}}$ entra a la base** porque mejora el valor de $z$.")
                            c_ext = list(c_o) + [c_nv]
                            A_ext = [list(A_o[i]) + [a_nv[i]] for i in range(len(b_o))]
                            vs_ext = list(vs_o) + [vs_nv]
                            mostrar_reoptimizacion(obj_t, c_ext, A_ext, sig_o, b_o, vs_ext, f"Agregando x_{len(c_o)+1}")

                # CASO 5: AGREGAR NUEVA RESTRICCIÓN
                elif caso_sens == "5. Agregar una Nueva Restricción":
                    st.markdown("**Regla:** Se evalúa la solución óptima actual $x^*$ en la nueva restricción. Si la cumple, $x^*$ sigue siendo óptima; si no la cumple, se pierde factibilidad y se aplica **Dual Simplex**.")
                    cols_nr = st.columns(len(c_o) + 2)
                    a_nr = [cols_nr[j].number_input(f"Coef. x_{j+1}", value=0.0, key=f"nr_a_{j}") for j in range(len(c_o))]
                    s_nr = cols_nr[len(c_o)].selectbox("Signo", ["<=", ">=", "="], key="nr_s")
                    b_nr = cols_nr[len(c_o) + 1].number_input(f"Recurso b_{len(b_o)+1}", value=0.0, key="nr_b")

                    if st.button("Evaluar Nueva Restricción y Recalcular Óptimo", type="primary"):
                        lhs_val = sum(to_frac(a_nr[j]) * res["x_orig_opt"][j] for j in range(len(c_o)))
                        b_nr_f = to_frac(b_nr)
                        cumple = (lhs_val <= b_nr_f) if s_nr == "<=" else ((lhs_val >= b_nr_f) if s_nr == ">=" else (lhs_val == b_nr_f))

                        st.latex(rf"\text{{Evaluación en }} x^*: \quad {fmt_latex_frac(lhs_val)} \; {s_nr} \; {fmt_latex_frac(b_nr_f)}")
                        if cumple:
                            st.success(f"✅ **La solución óptima actual $x^*$ satisface la nueva restricción:** No se pierde factibilidad ($z^* = {fmt_frac(res['z_opt'])}$).")
                        else:
                            st.warning("⚠️ **La solución óptima actual viola la nueva restricción (se pierde factibilidad):** Se incorpora la restricción y se re-optimiza.")
                            A_ext_r = [list(r) for r in A_o] + [a_nr]
                            s_ext_r = list(sig_o) + [s_nr]
                            b_ext_r = list(b_o) + [b_nr]
                            mostrar_reoptimizacion(obj_t, c_o, A_ext_r, s_ext_r, b_ext_r, vs_o, f"Agregando R{len(b_o)+1}")

                # CASO 6: DUAL SIMPLEX
                else:
                    ds = sr["res_ds"]
                    if not ds["valido"]:
                        st.info(ds["mensaje"])
                    else:
                        for p_ds in ds["pasos"]:
                            st.markdown(f"**{p_ds['titulo']}**")
                            st.table(pd.DataFrame([p_ds["row_z"]] + p_ds["rows"], columns=p_ds["headers"]))
                            st.caption(p_ds["nota"])

# ==============================================================================
# SECCIÓN 3: PROGRAMACIÓN DE METAS
# ==============================================================================
elif seccion == "🎯 Programación de Metas":
    with st.sidebar:
        st.markdown("---")
        st.subheader("⚡ Plantillas de Metas (Opcional)")
        if st.button("📥 Cargar Ejemplo de Cámaras (5 metas)"):
            st.session_state["metas_cfg"] = {
                "n": 2,
                "num_metas": 5,
                "num_est": 0,
                "metas": [
                    {"a": [2.0, 4.0], "b": 80.0, "prioridad": 1, "peso_dm": 0.0, "peso_dp": 1.0},
                    {"a": [3.0, 3.0], "b": 80.0, "prioridad": 1, "peso_dm": 0.0, "peso_dp": 1.0},
                    {"a": [1.0, 0.0], "b": 10.0, "prioridad": 2, "peso_dm": 30.0, "peso_dp": 0.0},
                    {"a": [0.0, 1.0], "b": 10.0, "prioridad": 2, "peso_dm": 40.0, "peso_dp": 0.0},
                    {"a": [30.0, 40.0], "b": 1200.0, "prioridad": 3, "peso_dm": 1.0, "peso_dp": 0.0},
                ],
                "est": [],
                "tag": f"camaras_{np.random.randint(10000)}"
            }
            st.rerun()
        if st.button("🧹 Limpiar Metas en Ceros"):
            st.session_state["metas_cfg"] = {
                "n": 2,
                "num_metas": 2,
                "num_est": 1,
                "metas": [
                    {"a": [0.0, 0.0], "b": 0.0, "prioridad": 1, "peso_dm": 1.0, "peso_dp": 0.0},
                    {"a": [0.0, 0.0], "b": 0.0, "prioridad": 2, "peso_dm": 0.0, "peso_dp": 1.0},
                ],
                "est": [{"a": [0.0, 0.0], "b": 0.0, "signo": "<="}],
                "tag": f"clean_{np.random.randint(10000)}"
            }
            st.rerun()

    m_cfg = st.session_state["metas_cfg"]

    st.header("🎯 Programación de Metas (Método Simplex Modificado)")
    c_g5 = st.columns(3)
    n_m = c_g5[0].number_input("Número de variables de decisión (n):", min_value=1, max_value=12, value=int(m_cfg["n"]), step=1)
    num_metas = c_g5[1].number_input("Número de metas:", min_value=1, max_value=12, value=int(m_cfg["num_metas"]), step=1)
    num_est = c_g5[2].number_input("Restricciones estructurales:", min_value=0, max_value=10, value=int(m_cfg["num_est"]), step=1)

    st.subheader("1. Restricciones Meta ($\\sum a_{ij} x_j + d_i^- - d_i^+ = b_i$)")
    meta_dict = {}
    for j in range(n_m):
        meta_dict[f"x_{j+1}"] = [
            float(m_cfg["metas"][i]["a"][j]) if (i < len(m_cfg["metas"]) and j < len(m_cfg["metas"][i]["a"])) else 0.0
            for i in range(num_metas)
        ]
    meta_dict["Meta (b_i)"] = [float(m_cfg["metas"][i]["b"]) if i < len(m_cfg["metas"]) else 0.0 for i in range(num_metas)]
    meta_dict["Prioridad (P_k)"] = [int(m_cfg["metas"][i]["prioridad"]) if i < len(m_cfg["metas"]) else (i + 1) for i in range(num_metas)]
    meta_dict["Peso d_i⁻"] = [float(m_cfg["metas"][i]["peso_dm"]) if i < len(m_cfg["metas"]) else 0.0 for i in range(num_metas)]
    meta_dict["Peso d_i⁺"] = [float(m_cfg["metas"][i]["peso_dp"]) if i < len(m_cfg["metas"]) else 0.0 for i in range(num_metas)]

    df_metas_edit = st.data_editor(
        pd.DataFrame(meta_dict),
        hide_index=True,
        use_container_width=True,
        key=f"ed_metas_{m_cfg['tag']}_{n_m}_{num_metas}"
    )
    metas_cap = [
        {
            "a": [df_metas_edit.loc[i, f"x_{j+1}"] for j in range(n_m)],
            "b": df_metas_edit.loc[i, "Meta (b_i)"],
            "prioridad": int(df_metas_edit.loc[i, "Prioridad (P_k)"]),
            "peso_dm": df_metas_edit.loc[i, "Peso d_i⁻"],
            "peso_dp": df_metas_edit.loc[i, "Peso d_i⁺"]
        }
        for i in range(num_metas)
    ]

    est_cap = []
    if num_est > 0:
        st.subheader("2. Restricciones Estructurales ($\\le, \\ge, =$)")
        est_dict = {}
        for j in range(n_m):
            est_dict[f"x_{j+1}"] = [
                float(m_cfg["est"][k]["a"][j]) if (k < len(m_cfg["est"]) and j < len(m_cfg["est"][k]["a"])) else 0.0
                for k in range(num_est)
            ]
        est_dict["Signo"] = [m_cfg["est"][k].get("signo", "<=") if k < len(m_cfg["est"]) else "<=" for k in range(num_est)]
        est_dict["Recurso (b_k)"] = [float(m_cfg["est"][k]["b"]) if k < len(m_cfg["est"]) else 0.0 for k in range(num_est)]
        df_est_edit = st.data_editor(
            pd.DataFrame(est_dict),
            hide_index=True,
            use_container_width=True,
            column_config={"Signo": st.column_config.SelectboxColumn(options=["<=", ">=", "="])},
            key=f"ed_est_{m_cfg['tag']}_{n_m}_{num_est}"
        )
        est_cap = [
            {
                "a": [df_est_edit.loc[k, f"x_{j+1}"] for j in range(n_m)],
                "signo": df_est_edit.loc[k, "Signo"],
                "b": df_est_edit.loc[k, "Recurso (b_k)"]
            }
            for k in range(num_est)
        ]

    if st.button("🎯 Resolver Programación de Metas", type="primary", use_container_width=True):
        res_g5 = resolver_programacion_metas(n_m, metas_cap, est_cap)
        if res_g5["infactible_est"]:
            st.error("❌ Las restricciones estructurales son infactibles entre sí.")
        else:
            st.subheader("📊 Tablas Iteración por Iteración")
            for p_m in res_g5["pasos"]:
                st.markdown(f"**{p_m['titulo']}**")
                st.table(pd.DataFrame(p_m["z_rows"] + p_m["rows"], columns=p_m["headers"]))
                st.caption(p_m["nota"])

            st.subheader("🏆 Solución Eficiente y Cumplimiento de Metas")
            st.table(pd.DataFrame({
                "Variable": [f"x_{j+1}" for j in range(n_m)],
                "Valor Eficiente": [fmt_frac(v) for v in res_g5["x_vals"]]
            }))
            st.table(pd.DataFrame(res_g5["resumen_metas"]))

# ==============================================================================
# SECCIÓN 4: MÉTODO GRÁFICO (2 VARIABLES)
# ==============================================================================
elif seccion == "📊 Método Gráfico (2 Variables)":
    st.header("📊 Método Gráfico y Región Factible (2 Variables)")
    c_g = st.columns(4)
    g_obj = c_g[0].selectbox("Tipo de Optimización:", ["Maximizar", "Minimizar"])
    c1_g = c_g[1].number_input("Coeficiente c₁ (x₁):", value=40.0)
    c2_g = c_g[2].number_input("Coeficiente c₂ (x₂):", value=30.0)
    m_g = c_g[3].number_input("Número de restricciones:", min_value=1, max_value=12, value=3, step=1)

    df_g_init = pd.DataFrame({
        "x₁": [4.0, 0.0, 6.0][:m_g] + [0.0] * max(0, m_g - 3),
        "x₂": [5.0, 1.0, 3.0][:m_g] + [0.0] * max(0, m_g - 3),
        "Signo": ["<="] * m_g,
        "Recurso (b_i)": [200.0, 25.0, 210.0][:m_g] + [0.0] * max(0, m_g - 3)
    })
    df_g_edit = st.data_editor(
        df_g_init,
        hide_index=True,
        use_container_width=True,
        column_config={"Signo": st.column_config.SelectboxColumn(options=["<=", ">=", "="])},
        key=f"ed_graf_{m_g}"
    )

    if st.button("📊 Graficar Región Factible", type="primary", use_container_width=True):
        A_g = [[df_g_edit.loc[i, "x₁"], df_g_edit.loc[i, "x₂"]] for i in range(m_g)]
        s_g = df_g_edit["Signo"].tolist()
        b_g = df_g_edit["Recurso (b_i)"].tolist()

        prep_g = preparar_modelo_universal(g_obj, [c1_g, c2_g], A_g, s_g, b_g, [">= 0", ">= 0"])
        res_g_check = resolver_simplex_revisado_2fases(prep_g)

        fig, ax = plt.subplots(figsize=(7, 4.5))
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
        ax.set_xlim(0, max_x)
        ax.set_ylim(0, max_y)
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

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
        for idx_v, (vx, vy) in enumerate(vertices):
            ax.plot(vx, vy, "ro", markersize=7)
            ax.annotate(f"V{idx_v+1}({vx},{vy})", (vx, vy), textcoords="offset points", xytext=(5, 5), fontsize=8)

        col_g1, col_g2 = st.columns([1.3, 1])
        with col_g1:
            st.pyplot(fig)
        with col_g2:
            if res_g_check["estado"] == "no_factible":
                st.error("❌ Solución No Factible: no existe región que cumpla todas las restricciones.")
            elif res_g_check["estado"] == "no_acotada":
                st.warning("⚠️ Solución No Acotada: la región factible es abierta y la función objetivo crece/decrece indefinidamente.")
            else:
                st.success(f"🏆 Solución Óptima: $z^* = {fmt_frac(res_g_check['z_opt'])}$")
            if vertices:
                st.table(pd.DataFrame([
                    {"Vértice": f"V{i+1}", "x₁": vx, "x₂": vy, "z": round(c1_g * vx + c2_g * vy, 4)}
                    for i, (vx, vy) in enumerate(vertices)
                ]))