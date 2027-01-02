"""Each Hessian step's stages in its body's order, and when each span is live.

A rule is (pattern, ranges, end). The first rule whose pattern is found in a
span's site holds. Ranges are "a-b", joined by "|" where a later stage carves
the span again and reads nothing of the earlier one's; a list gives one per
span at that site, in layout order. A range no present stage meets is a span
the path never uses. `end` is the function of 1bc1a84f4 that ends the range,
empty where the body holds the span to its end.
"""

ALL = "*"

STAGES = {
    "hessian_response": "jk moments gb solve response_g",
    "response_hessian": "build rows",
    "df_hessian": (
        "integrals columns explicit connection transition zc_connection orbital "
        "rotated zo_explicit relaxed share_walk share_connection share_explicit "
        "share_lxl"
    ),
    "hessian": "sum",
    "mp2_hessian_amplitudes": (
        "constants first_b rotation respond metric first_y fit two field"
    ),
    "mp2_hessian_response": "constants gamma jk product",
    "ccsd_hessian_amplitudes": (
        "constants start blocks xi solve rows densities fit quadratic"
    ),
    "ccsd_hessian_response": "constants core store",
    "casscf_hessian_response": (
        "integrals point solve root_point root third lxl rotation"
    ),
    "nevpt2_hessian_skeleton": (
        "up transform sym_g metric walk tau forms down explicit grams"
    ),
    "nevpt2_eigenvector_response": (
        "prelude pass_prelude spectrum lagrangian copies pass"
    ),
    "nevpt2_hessian_response": (
        "point walk run product partnered degenerate rotation multipliers build "
        "lxl apply xx e_rho l_ab"
    ),
}


def absent(case, step):
    """The stages of `step` that `case` does not run."""
    qd, one = case.endswith("_qd"), case.startswith(("deca_ss", "h2co_sc", "h2co_pc"))
    one = one and not qd
    if step == "df_hessian":
        if case.startswith(("gly", "benzene")):
            return set(STAGES[step].split()) - {"explicit"}
        shares = {s for s in STAGES[step].split() if s.startswith("share")}
        if one:
            return shares | {
                "transition",
                "zc_connection",
                "orbital",
                "rotated",
                "zo_explicit",
                "relaxed",
            }
        return {"explicit", "connection"} | (set() if qd else shares)
    if step == "casscf_hessian_response" and (one or qd):
        return {"root_point", "root", "third", "lxl", "rotation"}
    if step == "nevpt2_hessian_response":
        gone = {"l_ab"} if qd else {"xx", "e_rho", "partnered"}
        return gone | ({"degenerate"} if "_sc" in case else {"partnered"})
    return set()


RULES = {
    "hessian_response": [
        (r"layout\.rs:125<", "jk", "scf/gpu/src/hessian_response.rs mo_stacks"),
        (r"layout\.rs:126<", "gb", "scf/gpu/src/hessian_response/solve.rs g_and_b"),
        (
            r"layout\.rs:127<",
            "moments-solve",
            "scf/gpu/src/hessian_response/solve.rs solve_block",
        ),
        (
            r"layout\.rs:128<",
            "jk-gb|response_g",
            "scf/gpu/src/hessian_response/solve.rs g_and_b, response_g",
        ),
        (
            r"layout\.rs:129<",
            ["jk-response_g", "jk-gb"],
            "scf/gpu/src/hessian_response/solve.rs response_left_factors, g_and_b",
        ),
        (
            r"layout\.rs:131<",
            "gb-solve",
            "scf/gpu/src/hessian_response/solve.rs solve_block",
        ),
        (
            r"layout\.rs:132<",
            ["gb-solve", "solve-response_g"],
            "scf/gpu/src/hessian_response/solve.rs solve_block, response_g",
        ),
        (
            r"cphf\.rs:26[234]<",
            "jk-response_g",
            "scf/gpu/src/hessian_response/solve.rs sums_to_mo",
        ),
        (
            r"cphf\.rs:265<",
            "jk-solve",
            "scf/gpu/src/hessian_response/solve.rs solve_block",
        ),
        (r"pcg\.rs", "solve", "scf/gpu/src/hessian_response/solve.rs solve_block"),
        (r"layout\.rs:12[23]\b", "jk", "scf/gpu/src/hessian_response.rs mo_stacks"),
    ],
    "response_hessian": [
        (r"products\.rs:84<", ALL, "scf/gpu/src/hessian_response/products.rs rows"),
        (
            r"products\.rs:85<",
            ["build-rows", "rows"],
            "scf/gpu/src/hessian_response/products.rs rows",
        ),
        (
            r"products\.rs:86<",
            ["build", "rows", "build-rows", "build", "build", "build-rows"],
            "scf/gpu/src/hessian_response/products.rs run, rows",
        ),
        (r"products\.rs:87<", "rows", "scf/gpu/src/hessian_response/products.rs rows"),
    ],
    "hessian": [
        (r"", ALL, ""),
    ],
    "df_hessian": [
        (r"steps/hessian/df\.rs", ALL, "steps/src/steps/hessian/df.rs compute"),
        (
            r"body\.rs:15[18]\b",
            "explicit|zo_explicit|share_explicit",
            "mcscf/gpu/src/df_hessian/root.rs orbital",
        ),
        (
            r"body\.rs:160\b",
            "connection|zc_connection|rotated|share_connection",
            "mcscf/gpu/src/df_hessian/root.rs connection",
        ),
        (r"body\.rs:162<", "rotated", "mcscf/gpu/src/df_hessian/root.rs orbital"),
        (
            r"body\.rs:175<",
            "orbital|share_lxl",
            "mcscf/gpu/src/df_hessian/root.rs orbital",
        ),
        (
            r"body\.rs:16[67]\b",
            "columns|transition|orbital|relaxed|share_walk|share_lxl",
            "mcscf/gpu/src/df_hessian/body/run.rs atom_runs, zeta_shares",
        ),
        (
            r"body\.rs:193<",
            "columns-share_lxl",
            "mcscf/gpu/src/df_hessian/root.rs passes",
        ),
        (
            r"body\.rs:212<",
            "integrals",
            "mcscf/gpu/src/df_hessian/body/run.rs integrals",
        ),
        (
            r"body\.rs:20[89]<",
            "integrals-columns",
            "mcscf/gpu/src/df_hessian/root.rs points",
        ),
        (r"zeta_terms\.rs", "share_walk-share_lxl", "mcscf/gpu/src/zeta_terms.rs lxl"),
        (r"df_hessian/body\.rs:(197|20\d|21[01])<", ALL, ""),
        (r"strings/device\.rs|ci/sigma\.rs", ALL, ""),
    ],
    "mp2_hessian_amplitudes": [
        (
            r"amplitudes\.rs:870<",
            "first_b|two",
            "mp2/gpu/src/hessian/amplitudes.rs pass_two",
        ),
        (
            r"amplitudes\.rs:87[68]<",
            "respond|field",
            "mp2/gpu/src/hessian/amplitudes.rs amplitudes_part",
        ),
        (r"amplitudes\.rs:(877|888|889|892)<", ALL, ""),
        (
            r"amplitudes\.rs:89[01]<",
            "constants",
            "mp2/gpu/src/hessian/amplitudes.rs constants",
        ),
        (
            r"amplitudes\.rs:893<",
            "metric-fit",
            "mp2/gpu/src/hessian/amplitudes.rs coordinate",
        ),
        (
            r"amplitudes\.rs:89[45]<",
            "rotation-field",
            "mp2/gpu/src/hessian/amplitudes.rs amplitudes_part",
        ),
        (
            r"amplitudes\.rs:896<",
            "first_b|metric-fit",
            "mp2/gpu/src/hessian/amplitudes.rs first_order_b, coordinate",
        ),
        (r"amplitudes\.rs:897<", "fit", "mp2/gpu/src/hessian/amplitudes.rs coordinate"),
    ],
    "mp2_hessian_response": [
        (
            r"response\.rs:(774|775|779|782)<",
            "constants-jk",
            "mp2/gpu/src/hessian/response.rs jk_at_p",
        ),
        (
            r"response\.rs:(776|781)<",
            "constants-gamma",
            "mp2/gpu/src/hessian/response.rs gamma_store",
        ),
        (r"response\.rs:777<", ALL, "mp2/gpu/src/hessian/response.rs product"),
        (r"response\.rs:778<", "product", "mp2/gpu/src/hessian/response.rs product"),
        (
            r"response\.rs:780<",
            "constants|product",
            "mp2/gpu/src/hessian/response.rs product",
        ),
        (
            r"response\.rs:76[679]\b",
            "gamma-jk",
            "mp2/gpu/src/hessian/response.rs jk_at_p",
        ),
    ],
    "ccsd_hessian_amplitudes": [
        (r"eom/solve/cut\.rs", ALL, ""),
        (
            r"ccsd/hessian/amplitudes\.rs:1[12]\d<",
            "solve",
            "cc/gpu/src/ccsd/hessian/amplitudes.rs solve",
        ),
        (r"eom/solve/zeta\.rs", "quadratic", "cc/gpu/src/eom/solve/zeta.rs zeta"),
        (
            r"ccsd/hessian/store\.rs",
            "start-fit",
            "cc/gpu/src/ccsd/hessian/store.rs coordinate",
        ),
        (
            r"amplitudes/cut\.rs:79<",
            "xi-solve",
            "steps/src/steps/ccsd/hessian/amplitudes/body/stages.rs amplitudes",
        ),
        (
            r"amplitudes/cut\.rs:80<",
            "blocks|rows",
            "steps/src/steps/ccsd/hessian/amplitudes/body/stages.rs blocks, rows",
        ),
        (
            r"amplitudes/cut\.rs:81<",
            "constants-fit",
            "steps/src/steps/ccsd/hessian/amplitudes/body/stages.rs rows",
        ),
        (
            r"transform_derivative\.rs",
            "blocks|rows",
            "steps/src/steps/ccsd/hessian/amplitudes/body/stages.rs blocks, rows",
        ),
        (
            r"gradient/(fit|plan|store)\.rs",
            "fit",
            "steps/src/steps/ccsd/hessian/amplitudes/body/densities.rs row",
        ),
    ],
    "ccsd_hessian_response": [
        (
            r"body\.rs:53<",
            "store",
            "steps/src/steps/ccsd/hessian/response/body/stages.rs store_derivative",
        ),
        (
            r"body\.rs:57<",
            "constants-core",
            "steps/src/steps/ccsd/hessian/response/body/stages.rs core_derivative",
        ),
        (
            r"body\.rs:",
            ALL,
            "steps/src/steps/ccsd/hessian/response/body/stages.rs store_derivative",
        ),
    ],
    "casscf_hessian_response": [
        (
            r"cp\.rs:25[34]<",
            "integrals-root",
            "mcscf/gpu/src/df_hessian/cp/pass.rs one_pass",
        ),
        (
            r"cp\.rs:25[567]<",
            "point-rotation",
            "mcscf/gpu/src/df_hessian/sa.rs rotation_term",
        ),
        (
            r"cp\.rs:25[89]<",
            "point|root_point",
            "mcscf/gpu/src/df_hessian/cp/pass.rs one_pass",
        ),
        (
            r"cp\.rs:(260|261|266|274)\b",
            "point-root",
            "mcscf/gpu/src/df_hessian/cp/pass.rs one_pass",
        ),
        (
            r"tenants\.rs:(89|241)\b",
            "point-root",
            "mcscf/gpu/src/df_hessian/cp/pass.rs one_pass",
        ),
        (
            r"cp\.rs:265<",
            "integrals",
            "mcscf/gpu/src/df_hessian/cp/pass.rs sigma_integrals",
        ),
        (r"cp\.rs:275\b", "solve", "mcscf/gpu/src/df_hessian/cp/pass.rs hessian_solve"),
        (
            r"zvector/block\.rs",
            "solve",
            "mcscf/gpu/src/df_hessian/cp/pass.rs hessian_solve",
        ),
        (
            r"sa\.rs:184\b",
            "lxl-rotation",
            "mcscf/gpu/src/df_hessian/sa.rs operator_terms",
        ),
        (
            r"sa\.rs:185\b|third_derivative",
            "third-lxl",
            "mcscf/gpu/src/df_hessian/sa.rs operator_terms",
        ),
        (r"sa\.rs:192\b", "lxl", "mcscf/gpu/src/df_hessian/sa.rs operator_terms"),
        (r"sa\.rs:199\b", "rotation", "mcscf/gpu/src/df_hessian/sa.rs rotation_term"),
        (
            r"sa\.rs:205\b",
            "root_point-lxl",
            "mcscf/gpu/src/df_hessian/sa.rs operator_terms",
        ),
        (r"sa\.rs:206\b", "third-lxl", "mcscf/gpu/src/df_hessian/sa.rs operator_terms"),
        (r"sa\.rs:20[78]\b", "root-third", "mcscf/gpu/src/df_hessian/sa.rs third_term"),
        (
            r"sa\.rs:221\b",
            "third-rotation",
            "mcscf/gpu/src/df_hessian/sa.rs rotation_term",
        ),
        (r"cp\.rs:(251|252)<|strings/device|ci/sigma\.rs", ALL, ""),
    ],
    "nevpt2_hessian_skeleton": [
        (
            r"xy\.rs:221<",
            "transform|walk|explicit",
            "mcscf/gpu/src/adjoint_xy/stages.rs explicit_pass",
        ),
        (r"xy\.rs:238<", "sym_g-tau", "mcscf/gpu/src/adjoint_xy/stages.rs tau_grams"),
        (
            r"xy\.rs:(239|245)<",
            "up-down",
            "mcscf/gpu/src/adjoint_xy/stages.rs store_down",
        ),
        (r"xy\.rs:240<", "tau-down", "mcscf/gpu/src/adjoint_xy/stages.rs store_down"),
        (r"xy\.rs:241<", "walk", "mcscf/gpu/src/adjoint_xy/stages.rs walk_runs"),
        (
            r"xy\.rs:(242|243|251|254)<",
            "up-tau",
            "mcscf/gpu/src/adjoint_xy/stages.rs tau_grams",
        ),
        (r"xy\.rs:244<", "up-walk", "mcscf/gpu/src/adjoint_xy/stages.rs walk_runs"),
        (
            r"xy\.rs:(246|247|256)<",
            "up",
            "mcscf/gpu/src/adjoint_xy/stages.rs adjoint_up",
        ),
        (
            r"xy\.rs:24[89]<",
            "sym_g-forms",
            "mcscf/gpu/src/adjoint_xy/stages.rs ao_forms",
        ),
        (r"xy\.rs:250<", "metric-walk", "mcscf/gpu/src/adjoint_xy/stages.rs walk_runs"),
        (
            r"xy\.rs:(252|253|255)<",
            "up-forms",
            "mcscf/gpu/src/adjoint_xy/stages.rs ao_forms",
        ),
        (
            r"xy\.rs:25[78]<",
            "forms-explicit",
            "mcscf/gpu/src/adjoint_xy/stages.rs explicit_pass",
        ),
        (
            r"xy\.rs:259<",
            "metric-grams",
            "mcscf/gpu/src/adjoint_xy/stages.rs grams_down",
        ),
        (
            r"skeleton\.rs:81<",
            "up-explicit",
            "steps/src/steps/nevpt2/hessian/skeleton.rs compute",
        ),
    ],
    "nevpt2_eigenvector_response": [
        (
            r"tenants\.rs:(94|108)<",
            "pass",
            "steps/src/steps/nevpt2/hessian/eigenvector/pairs/stages.rs pass",
        ),
        (
            r"gradient/tenants\.rs:(106|107|111)<",
            "pass_prelude",
            "steps/src/steps/casscf/gradient/passes.rs prelude",
        ),
        (
            r"gradient/tenants\.rs:1[01]\d<",
            "pass_prelude-pass",
            "steps/src/steps/nevpt2/hessian/eigenvector/pairs/stages.rs pass",
        ),
        (
            r"point\.rs:(126|130|131|145)<",
            "prelude",
            "steps/src/steps/nevpt2/response/prelude.rs prelude",
        ),
        (
            r"lagrangian/spans\.rs:171<",
            "spectrum-lagrangian",
            "steps/src/steps/nevpt2/hessian/eigenvector/pairs/stages.rs lagrangian",
        ),
        (
            r"lagrangian/gate\.rs",
            "lagrangian",
            "steps/src/steps/nevpt2/hessian/eigenvector/pairs/stages.rs lagrangian",
        ),
        (
            r"lay\.rs:129<",
            "lagrangian-copies",
            "steps/src/steps/nevpt2/hessian/eigenvector/pairs/stages.rs copies",
        ),
        (
            r"pairs\.rs:120<",
            "copies-pass",
            "steps/src/steps/nevpt2/hessian/eigenvector/pairs/stages.rs pass",
        ),
        (
            r"point\.rs|mrpt/|lay\.rs",
            ALL,
            "steps/src/steps/nevpt2/hessian/eigenvector/pairs/carved.rs every_pair",
        ),
    ],
    "nevpt2_hessian_response": [
        (r"layout\.rs:185<", "l_ab", "steps/src/steps/nevpt2/hessian/terms.rs l_ab"),
        (r"layout\.rs:193<", ALL, ""),
        (
            r"layout\.rs:19[45]\b",
            "point",
            "steps/src/steps/nevpt2/hessian/body/point.rs point",
        ),
        (
            r"layout\.rs:197<",
            ["point-l_ab", "point-l_ab", "point|e_rho"],
            "steps/src/steps/nevpt2/hessian/terms.rs l_ab",
        ),
        (
            r"layout\.rs:198<",
            "point-l_ab",
            "steps/src/steps/nevpt2/hessian/terms.rs l_ab",
        ),
        (
            r"layout\.rs:199<",
            "point",
            "steps/src/steps/nevpt2/hessian/body/point.rs point",
        ),
        (
            r"layout\.rs:200<",
            ["point", "point-rotation", "point-rotation"],
            "steps/src/steps/nevpt2/hessian/body/product.rs rotation_terms",
        ),
        (
            r"layout\.rs:240\b",
            "lxl|l_ab",
            "steps/src/steps/nevpt2/hessian/terms.rs l_ab",
        ),
        (
            r"layout\.rs:(238|239)\b",
            "walk|lxl|l_ab",
            "steps/src/steps/nevpt2/hessian/coordinates/stacks.rs stacks",
        ),
        (
            r"layout\.rs:24[23]\b",
            "build-apply",
            "steps/src/steps/nevpt2/hessian/z_terms.rs run",
        ),
        (
            r"layout\.rs:24[56]\b",
            "l_ab",
            "steps/src/steps/nevpt2/hessian/terms.rs l_ab",
        ),
        (r"layout\.rs:250\b", "lxl", "steps/src/steps/nevpt2/hessian/z_terms.rs run"),
        (
            r"layout\.rs:258\b|sa_terms/spans\.rs:2",
            "l_ab",
            "steps/src/steps/nevpt2/hessian/terms.rs l_ab",
        ),
        (
            r"layout\.rs:261<",
            "walk-run",
            "steps/src/steps/nevpt2/hessian/coordinates/stacks.rs run_tangents",
        ),
        (
            r"layout\.rs:262<",
            [
                "walk-rotation",
                "walk-rotation",
                "walk-rotation",
                "walk-rotation",
                "walk-degenerate",
                "walk-run",
                "walk-run",
                "walk-run",
            ],
            "steps/src/steps/nevpt2/hessian/body/product.rs rotation_terms, product",
        ),
        (
            r"layout\.rs:264<",
            "run",
            "steps/src/steps/nevpt2/hessian/coordinates/stacks.rs accumulate_run",
        ),
        (
            r"layout\.rs:265<",
            "walk-run",
            "steps/src/steps/nevpt2/hessian/coordinates/stacks.rs in_coordinates",
        ),
        (
            r"layout\.rs:267<",
            ["apply-xx", "apply"],
            "steps/src/steps/nevpt2/hessian/z_terms.rs run",
        ),
        (
            r"layout\.rs:268<",
            ["multipliers-l_ab", "product-degenerate", "rotation", "rotation"],
            "steps/src/steps/nevpt2/hessian/body/product.rs product, rotation_terms",
        ),
        (
            r"product\.rs:168<",
            "product-partnered",
            "steps/src/steps/nevpt2/hessian/qd_product/stages.rs partnered",
        ),
        (
            r"product\.rs:169<",
            "product-degenerate",
            "steps/src/steps/nevpt2/hessian/degenerate.rs degenerate",
        ),
        (
            r"product\.rs:172<",
            "degenerate",
            "steps/src/steps/nevpt2/hessian/degenerate.rs degenerate",
        ),
        (
            r"product\.rs:192<",
            "WORK",
            "steps/src/steps/nevpt2/hessian/body/product.rs product, rotation_terms",
        ),
        (
            r"product\.rs:193<",
            "point-l_ab",
            "steps/src/steps/nevpt2/hessian/z_terms.rs run",
        ),
        (
            r"qd\.rs:94<",
            "partnered",
            "steps/src/steps/nevpt2/hessian/qd_product/stages.rs partnered",
        ),
        (
            r"zeta_terms/xx\.rs|qd\.rs:96",
            "xx",
            "steps/src/steps/nevpt2/hessian/qd.rs xx",
        ),
        (
            r"qd\.rs:97<",
            "apply-e_rho",
            "steps/src/steps/nevpt2/hessian/e_rho.rs places",
        ),
        (r"e_rho\.rs", "e_rho", "steps/src/steps/nevpt2/hessian/e_rho.rs places"),
        (r"strings/device|ci/sigma\.rs", ALL, ""),
    ],
}

# `work` at the NEVPT2 response: one span, the largest of three calls' needs,
# and the tangents' at one direction a run. Bytes, printed by the layout.
WORK = {
    "h2co_sc": (33323416, 352173360, 16604288, 28381816),
    "h2co_pc": (33323416, 106254304, 16604288, 28381816),
    "h2co_sc_qd": (33699472, 107648864, 16604288, 28569808),
    "h2co_pc_qd": (33699472, 107850176, 16604288, 28569808),
    "lrsb_pc_qd": (18467480488, 46166410032, 7442994312, 14241230680),
    "lrsb_sc_qd": (18467480488, 45872433456, 7442994312, 14241230680),
}
# Coordinates: 3N.
COORDINATES = {"h2co": 12, "lrsb": 183}
