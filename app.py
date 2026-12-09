from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from features import CLASS_FEATURES, REG_FEATURES, frame, validate

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Planetary Defense Analytics",page_icon="☄️",layout="wide")

@st.cache_resource
def models():
    return tuple(joblib.load(ROOT/"artifacts"/f"{name}.joblib") for name in ["classification","regression"])

st.title("☄️ Planetary Defense Analytics")
st.caption("HCL GUVI • NASA Small-Body Database • Educational model, not an impact warning")
report_path = ROOT / "reports" / "results.json"
report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
tab1,tab2,tab3=st.tabs(["Predict","Model evaluation","Dataset explorer"])

with tab1:
    st.markdown("Enter orbital elements and brightness. Albedo can be left unknown.")
    with st.form("asteroid"):
        a,b,c=st.columns(3)
        with a:
            axis=st.number_input("Semi-major axis a (AU)",value=1.25,format="%.5f")
            ecc=st.number_input("Eccentricity e",value=.20,format="%.6f")
            inc=st.number_input("Inclination i (degrees)",value=8.0)
        with b:
            node=st.number_input("Ascending node Ω (degrees)",value=120.0)
            peri=st.number_input("Argument of perihelion ω (degrees)",value=85.0)
            mean=st.number_input("Mean anomaly M (degrees)",value=170.0)
        with c:
            mag=st.number_input("Absolute magnitude H",value=19.0)
            refl=st.number_input("Geometric albedo (optional)",value=None,placeholder="Leave blank if unknown",format="%.4f")
        submitted=st.form_submit_button("Estimate properties",type="primary")
    if submitted:
        values=dict(a=axis,e=ecc,i=inc,om=node,w=peri,ma=mean,H=mag,albedo=refl)
        try:
            validate(values)
            clf,reg=models()
            xc,xr=frame(values,CLASS_FEATURES),frame(values,REG_FEATURES)
            pred=int(clf.predict(xc)[0])
            prob=float(clf.predict_proba(xc)[0,1])
            diam=float(reg.predict(xr)[0])
            a,b,c=st.columns(3)
            a.metric("Model classification","Potentially hazardous" if pred else "Not flagged")
            b.metric("Model score for PHA",f"{prob:.1%}")
            c.metric("Estimated diameter",f"{diam:,.3f} km")
            st.info("The model score is not the probability of an impact. The PHA model excludes brightness and MOID to avoid learning the label definition directly.")
        except ValueError as err: st.error(str(err))
        except FileNotFoundError: st.error("Missing model files. Run the training script first.")

with tab2:
    for kind in ["classification","regression"]:
        st.subheader(kind.title())
        if kind in report:
            evaluation = report[kind]
            st.caption(
                f"Selected model: {evaluation['selected_model']} · "
                f"Held-out rows: {evaluation['test_rows']:,}"
            )
        path=ROOT/"reports"/f"{kind}_comparison.csv"
        if path.exists(): st.dataframe(pd.read_csv(path).drop(columns="params"),hide_index=True)
        path=ROOT/"reports"/f"{kind}_evaluation.png"
        if path.exists(): st.image(str(path))
        path=ROOT/"reports"/f"{kind}_importance.csv"
        if path.exists():
            st.caption("Held-out permutation importance: how much score falls when a feature is shuffled.")
            st.dataframe(pd.read_csv(path),hide_index=True)

with tab3:
    if "data" in report:
        d = report["data"]
        st.metric("Catalog rows",f"{d['raw_rows']:,}")
        st.dataframe(pd.DataFrame(d["missing_by_selected_column"].items(),columns=["Field","Raw missing rows"]),hide_index=True)
    path=ROOT/"reports"/"eda.png"
    if path.exists(): st.image(str(path))
    st.caption("Diameter evaluation covers only catalog entries with a recorded positive diameter. It does not validate performance on uncatalogued objects.")
