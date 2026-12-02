"""PKG suspicious activity: payment patterns worth a review (pass-through, funnel, split payments, sudden spike,
round-trip), with the payment network and one customer page.  Run:  streamlit run streamlit_app.py   (PKG_APP_MODE=demo
for synthetic data).  Restricted to Compliance / AML and leadership (tipping-off risk)."""
import os

import streamlit as st

st.set_page_config(page_title="PKG suspicious activity", page_icon="🛡️", layout="wide")

from pkg_app import customer  # noqa: E402
from pkg_app.core import nav, state, ui  # noqa: E402
from pkg_app.fraud import pages as fraud  # noqa: E402
from pkg_app.network import pages as network  # noqa: E402

ui.inject_css()
mods = state.allowed_modules()
start = os.getenv("PKG_APP_START", "fraud")                    # landing page (fraud, network, customer)
spec = [("fraud", fraud.cards_page, "Suspicious activity", "🛡️", "suspicious-activity"),
        ("network", network.explorer_page, "Payment network", "🕸️", "network"),
        ("customer", customer.page, "Customer", "👤", "customer")]
spec = [s for s in spec if s[0] == "customer" or s[0] in mods]
if start not in [s[0] for s in spec]: start = spec[0][0]
pages = {k: st.Page(fn, title=t, icon=i, url_path=u, default=(k == start)) for k, fn, t, i, u in spec}
for name, page in pages.items():
    nav.register(name, page)
st.navigation(list(pages.values()), position="top").run()
