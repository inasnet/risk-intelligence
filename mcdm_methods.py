
import numpy as np
import pandas as pd
from scipy.optimize import linprog


def ahp(matrix):
    """AHP weights and consistency ratio."""
    matrix = np.asarray(matrix, dtype=float)
    n = len(matrix)

    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    index = np.argmax(eigenvalues.real)

    weights = np.abs(eigenvectors[:, index].real)
    weights /= weights.sum()

    lambda_max = eigenvalues[index].real
    ci = (lambda_max - n) / (n - 1)

    ri = {3: 0.58, 4: 0.90, 5: 1.12}
    cr = max(0, ci / ri.get(n, 1))

    return weights, cr


def bwm(best, worst, best_to_others, others_to_worst):
    """Linear Best-Worst Method."""
    bo = np.asarray(best_to_others, dtype=float)
    ow = np.asarray(others_to_worst, dtype=float)
    n = len(bo)

    constraints = []

    for j in range(n):
        row = np.zeros(n + 1)
        row[best] += 1
        row[j] -= bo[j]
        row[-1] = -1
        constraints.append(row)

        row = np.zeros(n + 1)
        row[best] -= 1
        row[j] += bo[j]
        row[-1] = -1
        constraints.append(row)

        row = np.zeros(n + 1)
        row[j] += 1
        row[worst] -= ow[j]
        row[-1] = -1
        constraints.append(row)

        row = np.zeros(n + 1)
        row[j] -= 1
        row[worst] += ow[j]
        row[-1] = -1
        constraints.append(row)

    objective = np.zeros(n + 1)
    objective[-1] = 1

    equality = np.zeros((1, n + 1))
    equality[0, :n] = 1

    result = linprog(
        objective,
        A_ub=np.array(constraints),
        b_ub=np.zeros(len(constraints)),
        A_eq=equality,
        b_eq=[1],
        bounds=[(0, None)] * (n + 1),
        method="highs"
    )

    if not result.success:
        raise ValueError(result.message)

    return result.x[:n], result.x[-1]


def entropy(matrix):
    """Objective weights using Shannon entropy."""
    x = np.asarray(matrix, dtype=float)
    p = x / x.sum(axis=0)

    terms = np.zeros_like(p)
    positive = p > 0
    terms[positive] = p[positive] * np.log(p[positive])

    e = -terms.sum(axis=0) / np.log(len(x))
    information = np.maximum(0, 1 - e)

    if information.sum() < 1e-12:
        raise ValueError("Entropy cannot distinguish these criteria.")

    return information / information.sum(), e


def critic(matrix):
    x = np.asarray(matrix, dtype=float)
    spread = np.ptp(x, axis=0)

    normalized = np.divide(
        x - x.min(axis=0),
        spread,
        out=np.zeros_like(x),
        where=spread > 0
    )

    std = normalized.std(axis=0, ddof=1)
    n = x.shape[1]
    correlation = np.eye(n)

    for j in range(n):
        for k in range(j + 1, n):
            if std[j] > 1e-12 and std[k] > 1e-12:
                rho = np.corrcoef(
                    normalized[:, j],
                    normalized[:, k]
                )[0, 1]
                correlation[j, k] = rho
                correlation[k, j] = rho

    information = std * (
        1 - np.abs(correlation)
    ).sum(axis=1)

    if information.sum() < 1e-12:
        raise ValueError("CRITIC cannot distinguish these criteria.")

    return information / information.sum(), correlation


RANKING_METHODS = [
    "WSM", "WPM", "WASPAS", "TOPSIS", "VIKOR", "MAUT",
    "Fuzzy TOPSIS", "Intuitionistic Fuzzy TOPSIS"
]


def triangular_from_scores(matrix, uncertainty=1):
    """Starting triplets on the application's 1-9 scale; editable by the user."""
    x = np.asarray(matrix, dtype=float)
    return np.stack([np.maximum(1, x - uncertainty), x,
                     np.minimum(9, x + uncertainty)], axis=-1)


def intuitionistic_from_scores(matrix, hesitation=0.1):
    """Starting (membership, non-membership) pairs, with explicit hesitation."""
    x = (np.asarray(matrix, dtype=float) - 1) / 8
    return np.stack([(1 - hesitation) * x,
                     (1 - hesitation) * (1 - x)], axis=-1)


def validate_fuzzy(values, shape, intuitionistic=False):
    x = np.asarray(values, dtype=float)
    components = 2 if intuitionistic else 3
    if x.shape != (*shape, components) or not np.isfinite(x).all():
        raise ValueError("Complete every fuzzy evaluation with finite numbers.")
    if intuitionistic:
        if (x < 0).any() or (x > 1).any() or (x.sum(axis=-1) > 1 + 1e-12).any():
            raise ValueError("Use 0 <= mu, nu <= 1 and mu + nu <= 1.")
    elif ((x < 1).any() or (x > 9).any()
          or (np.diff(x, axis=-1) < 0).any()):
        raise ValueError("Each triplet must satisfy 1 <= lower <= likely <= upper <= 9.")
    return x


def closeness(d_plus, d_minus):
    total = d_plus + d_minus
    return np.divide(d_minus, total, out=np.full_like(total, 0.5), where=total > 0)


def vikor_compromise(scores, utility, regret):
    """Course conditions: acceptable advantage and stability in both S and R."""
    order = np.argsort(scores, kind="stable")
    first = order[0]
    if len(order) == 1:
        return [int(first)], True, True
    threshold = 1 / (len(order) - 1)
    advantage = bool(scores[order[1]] - scores[first] >= threshold - 1e-12)
    stable = bool(np.isclose(utility[first], utility.min())
                  and np.isclose(regret[first], regret.min()))
    if not advantage:
        selected = [int(i) for i in order if scores[i] - scores[first] < threshold]
    elif not stable:
        selected = [int(i) for i in order[:2]]
    else:
        selected = [int(first)]
    return selected, advantage, stable


def ranking(matrix, weights, method, lam=0.5, fuzzy=None, intuitionistic=None):
    """
    All criteria are benefit-oriented for risk priority:
    a higher input score means a higher intervention priority.
    """
    x = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)

    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Use a non-empty, finite decision matrix.")
    if (x < 1).any() or (x > 9).any():
        raise ValueError("Scores must be between 1 and 9.")
    if (w.shape != (x.shape[1],) or not np.isfinite(w).all()
            or (w < 0).any() or w.sum() <= 0):
        raise ValueError("Use one non-negative weight per criterion, with a positive sum.")
    w = w / w.sum()
    if not 0 <= lam <= 1:
        raise ValueError("The compromise parameter must be between 0 and 1.")

    if method == "MAUT":
        # Fixed bounds allow absolute evaluation, independent of the other risks.
        return ((x - 1) / 8) @ w, False, {}

    if method == "VIKOR":
        spread = np.ptp(x, axis=0)
        gap = np.divide(x.max(axis=0) - x, spread,
                        out=np.zeros_like(x), where=spread > 0) * w
        utility = gap.sum(axis=1)
        regret = gap.max(axis=1)
        def scale(values):
            span = np.ptp(values)
            return (values - values.min()) / span if span > 1e-12 else np.zeros_like(values)
        q = lam * scale(utility) + (1 - lam) * scale(regret)
        selected, advantage, stable = vikor_compromise(q, utility, regret)
        compromise = np.zeros(len(x), dtype=bool)
        compromise[selected] = True
        return q, True, {"S": utility, "R": regret, "Compromise": compromise}

    if method == "Fuzzy TOPSIS":
        if fuzzy is None:
            raise ValueError("Save triangular evaluations in Risk Assessment first.")
        triangle = validate_fuzzy(fuzzy, x.shape)
        normalized = triangle / triangle[:, :, 2].max(axis=0)[None, :, None]
        # Crisp weights are degenerate fuzzy weights (w, w, w).
        weighted = normalized * w[None, :, None]
        d_plus = np.sqrt(np.mean((weighted - 1) ** 2, axis=-1)).sum(axis=1)
        d_minus = np.sqrt(np.mean(weighted ** 2, axis=-1)).sum(axis=1)
        return closeness(d_plus, d_minus), False, {
            "Ideal distance": d_plus, "Anti-ideal distance": d_minus}

    if method == "Intuitionistic Fuzzy TOPSIS":
        if intuitionistic is None:
            raise ValueError("Save intuitionistic evaluations in Risk Assessment first.")
        pairs = validate_fuzzy(intuitionistic, x.shape, intuitionistic=True)
        # Embed each crisp weight as the intuitionistic pair (w, 1-w).
        mu = pairs[:, :, 0] * w
        nu = pairs[:, :, 1] + (1 - w) - pairs[:, :, 1] * (1 - w)
        weighted = np.stack([mu, nu, np.maximum(0, 1 - mu - nu)], axis=-1)
        ideal_mu, ideal_nu = mu.max(axis=0), nu.min(axis=0)
        anti_mu, anti_nu = mu.min(axis=0), nu.max(axis=0)
        ideal = np.stack([ideal_mu, ideal_nu, 1 - ideal_mu - ideal_nu], axis=-1)
        anti = np.stack([anti_mu, anti_nu, 1 - anti_mu - anti_nu], axis=-1)
        d_plus = np.sqrt(((weighted - ideal) ** 2).sum(axis=(1, 2)) / (2 * x.shape[1]))
        d_minus = np.sqrt(((weighted - anti) ** 2).sum(axis=(1, 2)) / (2 * x.shape[1]))
        return closeness(d_plus, d_minus), False, {
            "Ideal distance": d_plus, "Anti-ideal distance": d_minus}

    if method in ("WSM", "WPM", "WASPAS"):
        normalized = x / x.max(axis=0)
        wsm = normalized @ w
        wpm = np.prod(normalized ** w, axis=1)

        if method == "WSM":
            return wsm, False, {}

        if method == "WPM":
            return wpm, False, {}

        return lam * wsm + (1 - lam) * wpm, False, {}

    if method == "TOPSIS":
        normalized = x / np.sqrt((x ** 2).sum(axis=0))
        weighted = normalized * w

        ideal = weighted.max(axis=0)
        anti_ideal = weighted.min(axis=0)

        d_plus = np.linalg.norm(weighted - ideal, axis=1)
        d_minus = np.linalg.norm(weighted - anti_ideal, axis=1)

        denominator = d_plus + d_minus
        score = np.divide(
            d_minus,
            denominator,
            out=np.full(len(x), 0.5),
            where=denominator > 0
        )

        return score, False, {
            "Ideal distance": d_plus,
            "Anti-ideal distance": d_minus
        }

    raise ValueError(f"Unknown ranking method: {method}")


def ranking_table(matrix, weights, method, risks, lam=0.5, fuzzy=None, intuitionistic=None):
    scores, ascending, details = ranking(
        matrix, weights, method, lam, fuzzy, intuitionistic
    )

    result = pd.DataFrame({
        "Risk": risks,
        "Score": scores,
        **details
    })

    result = result.sort_values(
        "Score", ascending=ascending, kind="stable"
    ).reset_index(drop=True)

    result.insert(0, "Rank", result["Score"].rank(
        method="min", ascending=ascending).astype(int))

    return result
