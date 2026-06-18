# ui_matcher.replicator — component cloning pipeline (v2, in progress)
#
# The matcher (ui_matcher.core / pipeline) is the LOCATOR: screenshot + URL -> the
# element that matches. The replicator is the back half: take that element and
# reproduce it (appearance + interactivity) in a target framework.
#
# First step implemented: target.expand_to_component — see target.py.
