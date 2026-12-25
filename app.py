import streamlit as st
from src.predict import predict_student_performance

MAE, RMSE, R2 = 10.49, 13.40, 0.162

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap');

:root { --ink:#182642; --muted:#5b667c; --rule:#d9dee8; --blue:#2747c7; --mark:#ffd95a; }

.stApp { background:#f2f4f8; color:var(--ink); }
.stApp p, .stApp label, .stApp button, .stApp input { font-family:'Instrument Sans', sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .score { font-family:'Bricolage Grotesque', sans-serif; color:var(--ink); }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1080px; padding-top:4rem; }

.stApp h1 { font-size:clamp(2.2rem, 5vw, 3.6rem); line-height:1.05; letter-spacing:-.02em; padding:0; }
.lede { color:var(--muted); font-size:1.08rem; max-width:52ch; margin:.6rem 0 2rem; }
.stApp h3 { font-size:1.2rem; padding:.2rem 0 .4rem; }

[data-testid="stForm"] { background:#fff; border:1px solid var(--rule); border-radius:6px; padding:1.8rem; }
[data-testid="stFormSubmitButton"] button {
    background:var(--ink); border:0; border-radius:4px; padding:.75rem; margin-top:.8rem;
}
[data-testid="stFormSubmitButton"] button p { color:#fff; font-weight:600; }
[data-testid="stFormSubmitButton"] button:hover { background:var(--blue); }

/* The result slip */
.slip { background:#fff; border:1px solid var(--rule); border-top:6px solid var(--ink);
        border-radius:2px 2px 6px 6px; padding:1.8rem; }
.slip p { margin:0; color:var(--muted); }
.score { font-size:6rem; font-weight:700; line-height:1; margin:.5rem 0 1.6rem; letter-spacing:-.04em; }
.score small { font-size:1.3rem; font-weight:500; color:var(--muted); letter-spacing:0; }
.scale { position:relative; height:34px; border-bottom:2px solid var(--ink);
         background:repeating-linear-gradient(90deg, var(--rule) 0 1px, transparent 1px 10%); }
.band { position:absolute; top:8px; bottom:0; background:var(--mark); }
.pin { position:absolute; top:0; bottom:-2px; width:3px; margin-left:-1.5px; background:var(--blue); }
.ends { display:flex; justify-content:space-between; font-size:.8rem; color:var(--muted); margin:.3rem 0 1.4rem; }
.slip .note { border-top:1px dashed var(--rule); padding-top:1rem; font-size:.92rem; }
.foot { color:var(--muted); font-size:.85rem; margin-top:2.5rem; border-top:1px solid var(--rule); padding-top:1rem; }
</style>
""", unsafe_allow_html=True)


def slip(score=None):
    """Draws the result slip, empty until a prediction exists."""
    if score is None:
        number, band, note = "––", "", "Fill in the details and select Predict score to see the estimate here."
    else:
        low, high = max(score - MAE, 0), min(score + MAE, 100)
        pin = min(max(score, 0), 100)
        number = f"{score:.1f}"
        band = (f'<div class="band" style="left:{low}%;width:{high - low}%"></div>'
                f'<div class="pin" style="left:{pin}%"></div>')
        note = (f"The shaded range, {low:.0f} to {high:.0f}, shows the model's average error "
                "on either side. Actual scores can fall outside it.")
    st.markdown(
        '<div class="slip">'
        '<p>Estimated average score</p>'
        f'<div class="score">{number}<small> / 100</small></div>'
        f'<div class="scale">{band}</div>'
        '<div class="ends"><span>0</span><span>50</span><span>100</span></div>'
        f'<p class="note">{note}</p>'
        '</div>',
        unsafe_allow_html=True,
    )


st.title("Student Performance Predictor")
st.markdown(
    '<p class="lede">Estimate a student\'s average academic score '
    'from their background and course preparation.</p>',
    unsafe_allow_html=True,
)

form_col, result_col = st.columns([1.25, 1], gap="large")

with form_col:
    with st.form("prediction_form"):
        st.subheader("About the student")
        col1, col2 = st.columns(2)
        gender = col1.radio("Gender", ["female", "male"], horizontal=True,
                            format_func=str.capitalize)
        race_ethnicity = col2.selectbox(
            "Race / ethnicity",
            ["group A", "group B", "group C", "group D", "group E"],
            format_func=str.capitalize,
        )

        st.subheader("Education and support")
        parental_education = st.selectbox(
            "Parents' level of education",
            ["some high school", "high school", "some college",
             "associate's degree", "bachelor's degree", "master's degree"],
            format_func=str.capitalize,
        )
        col3, col4 = st.columns(2)
        lunch = col3.radio("Lunch type", ["standard", "free/reduced"],
                           format_func=str.capitalize)
        test_preparation = col4.radio(
            "Test preparation course", ["none", "completed"],
            format_func={"none": "Not taken", "completed": "Completed"}.get,
        )

        submitted = st.form_submit_button("Predict score", use_container_width=True)

with result_col:
    prediction = None
    if submitted:
        try:
            with st.spinner("Calculating..."):
                prediction = float(predict_student_performance(
                    gender=gender,
                    race_ethnicity=race_ethnicity,
                    parental_level_of_education=parental_education,
                    lunch=lunch,
                    test_preparation_course=test_preparation,
                ))
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    slip(prediction)

    with st.expander("How accurate is this?"):
        st.write(
            f"The model is a linear regression with an MAE of {MAE}, an RMSE of {RMSE:.2f} "
            f"and an R² of {R2}. It explains only about {R2:.0%} of the differences "
            "between students' scores, so treat the number as a rough guide and "
            "not a judgement of anyone's ability."
        )

st.markdown(
    '<div class="foot">A machine learning project built with Python, '
    'scikit-learn and Streamlit.</div>',
    unsafe_allow_html=True,
)