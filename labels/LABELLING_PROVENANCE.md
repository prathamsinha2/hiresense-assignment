# How the labels were made

These labels were **not** written by a human. Five independent Claude subagents (one per brief) each read RUBRIC.md, the brief and the 30 profiles in their sheet and labelled them. They were not shown the generator's answer key (data/truth.json, defects.json) or the project code. Their reports flagged ambiguous rows; one inconsistency (treatment of a skill absent from a work history) was resolved uniformly afterwards, see the clarification in RUBRIC.md.

Limits: AI-drafted labels share the labeller family's biases, the rubric author and the program author are the same, and the one rule clarification above matches the program's behaviour. Treat agreement numbers as optimistic. A human review of the held-out rows (10 per brief) is the best next step.

Fresh held-out set (labels_holdout/, data_holdout/): created after the code was frozen, labelled by five new Claude subagents (not a human), scored once. See ENGINEERING_NOTE.md section 5a-2.
