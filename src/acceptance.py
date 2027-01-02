"""
Acceptance criterion of the Critic module.

A recipe is accepted only when
  (1) every configured judge returned a valid, parsable score,
  (2) the mean score is >= mean_threshold, and
  (3) every individual score is >= individual_threshold.

With the defaults (8.5 / 8.5) this is the criterion reported in the manuscript
("both the mean score and every one of the seven individual reviewer scores >= 8.5/10").

This module has no third-party dependencies so it can be unit-tested offline.
"""

DEFAULT_MEAN_THRESHOLD = 8.5
DEFAULT_INDIVIDUAL_THRESHOLD = 8.5


def get_thresholds(config):
    """Read thresholds from config['critic']['acceptance'], falling back to the defaults."""
    acc = ((config or {}).get('critic') or {}).get('acceptance') or {}
    mean_thr = float(acc.get('mean_threshold', DEFAULT_MEAN_THRESHOLD))
    ind_thr = float(acc.get('individual_threshold', DEFAULT_INDIVIDUAL_THRESHOLD))
    return mean_thr, ind_thr


def evaluate_scores(details, mean_threshold=DEFAULT_MEAN_THRESHOLD,
                    individual_threshold=DEFAULT_INDIVIDUAL_THRESHOLD):
    """
    Apply the acceptance criterion to a list of judge results.

    Each element of `details` is a dict with at least a 'score' key; a judge whose
    response could not be obtained or parsed carries 'parse_failed': True.

    Returns a dict with: accepted, avg_score, min_score, n_valid, n_failed, failed_judges, reason.
    avg_score and min_score are computed over valid scores only.
    """
    valid, failed = [], []
    for r in details:
        s = r.get('score')
        if r.get('parse_failed') or not isinstance(s, (int, float)) or isinstance(s, bool):
            failed.append(r.get('judge_model', 'unknown'))
        else:
            valid.append(float(s))

    avg_score = sum(valid) / len(valid) if valid else 0.0
    min_score = min(valid) if valid else 0.0

    if not details:
        accepted, reason = False, "no judge results"
    elif failed:
        accepted, reason = False, f"{len(failed)} judge(s) without a valid score: {', '.join(failed)}"
    elif avg_score < mean_threshold:
        accepted, reason = False, f"mean score {avg_score:.2f} < {mean_threshold}"
    elif min_score < individual_threshold:
        accepted, reason = False, f"lowest individual score {min_score:.2f} < {individual_threshold}"
    else:
        accepted, reason = True, (f"mean {avg_score:.2f} >= {mean_threshold} and all "
                                  f"{len(valid)} scores >= {individual_threshold}")

    return {
        "accepted": accepted,
        "avg_score": avg_score,
        "min_score": min_score,
        "n_valid": len(valid),
        "n_failed": len(failed),
        "failed_judges": failed,
        "mean_threshold": mean_threshold,
        "individual_threshold": individual_threshold,
        "reason": reason,
    }
