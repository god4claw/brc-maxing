"""Visual audit after evaluation. Never used to train, select or relabel."""

ARCHIVE_REVIEW = {
    (34, "you"): "Mark",
    (41, "why"): "you",
    (64, "all"): "absolutely",
    (80, "opposite"): "the",
    (80, "hand"): "opposite",
}


def suspected(mode, row):
    if mode == "archive":
        return ARCHIVE_REVIEW.get((row["group"], row["word"]))
    return None
