"""Routes the unchanged analysis workflow's output into its collapsed run log."""
import streamlit as st


class DashboardRouter:
    def __init__(self, run_log):
        self.active = run_log

    def set_section(self, name):
        # Analysis sections are summarized in the dashboard after the run.
        return None

    def __getattr__(self, name):
        target = getattr(st, name)
        if not callable(target):
            return target

        def routed(*args, **kwargs):
            with self.active:
                return target(*args, **kwargs)
        return routed
