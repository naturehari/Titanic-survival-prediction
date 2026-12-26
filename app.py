from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Page configuration (must be first Streamlit command)
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon=":material/directions_boat:",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent / "titanic_model.pkl"

FEATURE_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked_Q",
    "Embarked_S",
]

PCLASS_LABELS = {
    1: "1st Class",
    2: "2nd Class",
    3: "3rd Class",
}

EMBARKED_LABELS = {
    "C": "C — Cherbourg",
    "Q": "Q — Queenstown",
    "S": "S — Southampton",
}

TITANIC_BANNER_SVG = """
<div style="
    width: 100%;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #26354D;
    background: linear-gradient(180deg, #07101E 0%, #0D1E36 62%, #0F2B47 100%);
    margin-bottom: 0.25rem;
">
  <svg viewBox="0 0 840 132" width="100%" height="132" preserveAspectRatio="xMidYMid slice"
       role="img" aria-label="Minimalist silhouette illustration of the RMS Titanic sailing across calm midnight water"
       xmlns="http://www.w3.org/2000/svg" style="display: block;">
    <defs>
      <linearGradient id="skyGlow" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#07101E"/>
        <stop offset="68%" stop-color="#0E223D"/>
        <stop offset="100%" stop-color="#143252"/>
      </linearGradient>
      <linearGradient id="waterGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#0F2A44"/>
        <stop offset="100%" stop-color="#081322"/>
      </linearGradient>
      <linearGradient id="goldRule" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#D4AF37" stop-opacity="0"/>
        <stop offset="50%" stop-color="#D4AF37" stop-opacity="0.75"/>
        <stop offset="100%" stop-color="#D4AF37" stop-opacity="0"/>
      </linearGradient>
    </defs>

    <!-- Night sky -->
    <rect width="840" height="132" fill="url(#skyGlow)"/>

    <!-- Subtle stars -->
    <circle cx="88" cy="24" r="1.1" fill="#E2E8F0" opacity="0.6"/>
    <circle cx="152" cy="40" r="0.9" fill="#CBD5E1" opacity="0.45"/>
    <circle cx="235" cy="18" r="1.2" fill="#F8FAFC" opacity="0.55"/>
    <circle cx="318" cy="30" r="0.8" fill="#CBD5E1" opacity="0.4"/>
    <circle cx="512" cy="22" r="1.0" fill="#E2E8F0" opacity="0.5"/>
    <circle cx="604" cy="16" r="1.2" fill="#F8FAFC" opacity="0.65"/>
    <circle cx="678" cy="36" r="0.9" fill="#CBD5E1" opacity="0.4"/>
    <circle cx="754" cy="24" r="1.1" fill="#E2E8F0" opacity="0.55"/>

    <!-- Subtle moon halo -->
    <circle cx="694" cy="34" r="18" fill="#7DD3FC" opacity="0.06"/>
    <circle cx="694" cy="34" r="9" fill="#E2E8F0" opacity="0.16"/>

    <!-- Distant smoke plumes -->
    <path d="M 358 36 C 340 24, 314 21, 286 24 C 312 16, 338 17, 358 30 Z" fill="#94A3B8" opacity="0.14"/>
    <path d="M 392 36 C 374 23, 348 19, 318 22 C 345 14, 372 15, 392 29 Z" fill="#94A3B8" opacity="0.16"/>
    <path d="M 426 36 C 408 23, 382 19, 352 22 C 379 14, 406 15, 426 29 Z" fill="#94A3B8" opacity="0.16"/>

    <!-- RMS Titanic silhouette -->
    <!-- Masts -->
    <line x1="305" y1="74" x2="309" y2="26" stroke="#CBD5E1" stroke-width="1.2" opacity="0.6"/>
    <line x1="518" y1="74" x2="515" y2="26" stroke="#CBD5E1" stroke-width="1.2" opacity="0.6"/>
    <line x1="309" y1="28" x2="515" y2="28" stroke="#94A3B8" stroke-width="0.6" opacity="0.35"/>

    <!-- Four iconic funnels with subtle brass/gold bands -->
    <g>
      <polygon points="354,60 357,36 371,36 373,60" fill="#1E293B"/>
      <rect x="356.5" y="36" width="14.5" height="5" fill="#0F172A"/>
      <rect x="356" y="41" width="15.5" height="3.2" fill="#D4AF37" opacity="0.82"/>

      <polygon points="388,60 391,36 405,36 407,60" fill="#1E293B"/>
      <rect x="390.5" y="36" width="14.5" height="5" fill="#0F172A"/>
      <rect x="390" y="41" width="15.5" height="3.2" fill="#D4AF37" opacity="0.82"/>

      <polygon points="422,60 425,36 439,36 441,60" fill="#1E293B"/>
      <rect x="424.5" y="36" width="14.5" height="5" fill="#0F172A"/>
      <rect x="424" y="41" width="15.5" height="3.2" fill="#D4AF37" opacity="0.82"/>

      <polygon points="456,60 459,36 473,36 475,60" fill="#1E293B"/>
      <rect x="458.5" y="36" width="14.5" height="5" fill="#0F172A"/>
      <rect x="458" y="41" width="15.5" height="3.2" fill="#D4AF37" opacity="0.82"/>
    </g>

    <!-- Superstructure decks -->
    <rect x="322" y="59" width="184" height="10" rx="1" fill="#334155"/>
    <rect x="308" y="68" width="212" height="9" rx="1" fill="#475569"/>

    <!-- Tiny warm porthole/deck lights -->
    <g fill="#FDE68A" opacity="0.72">
      <rect x="328" y="62.5" width="4" height="2"/>
      <rect x="338" y="62.5" width="4" height="2"/>
      <rect x="348" y="62.5" width="4" height="2"/>
      <rect x="360" y="62.5" width="4" height="2"/>
      <rect x="372" y="62.5" width="4" height="2"/>
      <rect x="384" y="62.5" width="4" height="2"/>
      <rect x="396" y="62.5" width="4" height="2"/>
      <rect x="408" y="62.5" width="4" height="2"/>
      <rect x="420" y="62.5" width="4" height="2"/>
      <rect x="432" y="62.5" width="4" height="2"/>
      <rect x="444" y="62.5" width="4" height="2"/>
      <rect x="456" y="62.5" width="4" height="2"/>
      <rect x="468" y="62.5" width="4" height="2"/>
      <rect x="480" y="62.5" width="4" height="2"/>
      <rect x="492" y="62.5" width="4" height="2"/>
      <circle cx="322" cy="83" r="1.1"/>
      <circle cx="338" cy="83" r="1.1"/>
      <circle cx="354" cy="83" r="1.1"/>
      <circle cx="370" cy="83" r="1.1"/>
      <circle cx="386" cy="83" r="1.1"/>
      <circle cx="402" cy="83" r="1.1"/>
      <circle cx="418" cy="83" r="1.1"/>
      <circle cx="434" cy="83" r="1.1"/>
      <circle cx="450" cy="83" r="1.1"/>
      <circle cx="466" cy="83" r="1.1"/>
      <circle cx="482" cy="83" r="1.1"/>
      <circle cx="498" cy="83" r="1.1"/>
      <circle cx="514" cy="83" r="1.1"/>
    </g>

    <!-- Hull -->
    <path d="M 244 76 L 588 73 L 574 96 L 260 96 Z" fill="#0B1322"/>
    <path d="M 244 76 L 588 73 L 586 76.5 L 246 79 Z" fill="#94A3B8" opacity="0.35"/>
    <line x1="258" y1="90.5" x2="576" y2="90.5" stroke="#D4AF37" stroke-width="1" opacity="0.55"/>

    <!-- North Atlantic water -->
    <rect x="0" y="95" width="840" height="37" fill="url(#waterGrad)"/>
    <path d="M 0 96 Q 105 92, 210 96 T 420 96 T 630 96 T 840 96" fill="none" stroke="#38BDF8" stroke-width="1" opacity="0.35"/>
    <path d="M 0 107 Q 140 103, 280 107 T 560 107 T 840 107" fill="none" stroke="#7DD3FC" stroke-width="0.8" opacity="0.18"/>
    <path d="M 0 119 Q 120 116, 240 119 T 480 119 T 720 119 T 840 119" fill="none" stroke="#38BDF8" stroke-width="0.6" opacity="0.14"/>

    <!-- Subtle gold reflection line on water -->
    <line x1="120" y1="95.5" x2="720" y2="95.5" stroke="url(#goldRule)" stroke-width="1.2"/>

    <!-- Subtle historical coordinates stamp -->
    <text x="20" y="121" fill="#94A3B8" font-family="Inter, sans-serif" font-size="9" letter-spacing="1.8" opacity="0.55">
      RMS TITANIC · APRIL 1912
    </text>
    <text x="820" y="121" text-anchor="end" fill="#94A3B8" font-family="Inter, sans-serif" font-size="9" letter-spacing="1.6" opacity="0.55">
      NORTH ATLANTIC · 1912
    </text>
  </svg>
</div>
"""


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

# --- Header ---
st.html(TITANIC_BANNER_SVG)
st.title("Titanic Survival Prediction", text_alignment="center")
st.markdown(
    "Estimate whether a passenger would have survived the 1912 Titanic disaster "
    "using a trained Random Forest machine learning model.",
    text_alignment="center",
)

with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
    st.badge("Random Forest Classifier", icon=":material/forest:", color="blue")
    st.badge("83.09% CV Accuracy", icon=":material/verified:", color="green")
    st.badge("80.45% Test Accuracy", icon=":material/fact_check:", color="blue")
    st.badge("Titanic Dataset", icon=":material/history_edu:", color="gray")

st.space("small")

# --- Passenger Input Sections ---
with st.card(
    "Passenger Information",
    icon=":material/person:",
    caption="Core demographic details and cabin class",
):
    col_class, col_sex = st.columns(2, gap="medium")
    with col_class:
        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3],
            format_func=lambda c: PCLASS_LABELS[c],
            key="pclass",
            help="Cabin class recorded on the passenger ticket (1 = upper, 2 = middle, 3 = lower).",
        )
    with col_sex:
        sex = st.selectbox(
            "Gender",
            ["Male", "Female"],
            key="sex",
            help="Mapped identically to the trained model: Male = 0, Female = 1.",
        )
        sex_value = 0 if sex == "Male" else 1

    age = st.slider(
        "Age",
        min_value=1,
        max_value=80,
        value=25,
        key="age",
        help="Passenger age in years.",
    )

fam_col, ticket_col = st.columns(2, gap="medium")

with fam_col:
    with st.card(
        "Family Information",
        icon=":material/family_restroom:",
        caption="Relatives travelling aboard with the passenger",
    ):
        sibsp = st.number_input(
            "Number of Siblings/Spouses",
            min_value=0,
            max_value=8,
            value=0,
            step=1,
            key="sibsp",
            help="Number of siblings or spouses aboard the Titanic.",
        )
        parch = st.number_input(
            "Number of Parents/Children",
            min_value=0,
            max_value=6,
            value=0,
            step=1,
            key="parch",
            help="Number of parents or children aboard the Titanic.",
        )
        total_family = sibsp + parch
        family_label = "member" if total_family == 1 else "members"
        st.space("stretch")
        st.caption(f"Travelling with {total_family} family {family_label}.")

with ticket_col:
    with st.card(
        "Ticket Information",
        icon=":material/confirmation_number:",
        caption="Ticket fare and port of embarkation",
    ):
        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            value=30.0,
            step=1.0,
            format="%.2f",
            key="fare",
            help="Passenger ticket fare value from the Titanic dataset.",
        )
        embarked = st.selectbox(
            "Embarked Port",
            ["C", "Q", "S"],
            format_func=lambda p: EMBARKED_LABELS[p],
            key="embarked",
            help="Port where the passenger boarded the Titanic.",
        )
        st.space("stretch")
        st.caption(f"Boarding port code: {embarked}")

st.space("xsmall")

predict_clicked = st.button(
    "Predict Survival",
    type="primary",
    icon=":material/analytics:",
    width="stretch",
    key="predict_button",
)

# --- Prediction Result ---
if predict_clicked:
    input_data = pd.DataFrame(
        [
            [
                pclass,
                sex_value,
                age,
                sibsp,
                parch,
                fare,
                1 if embarked == "Q" else 0,
                1 if embarked == "S" else 0,
            ]
        ],
        columns=FEATURE_COLUMNS,
    )

    prediction = model.predict(input_data)[0]

    st.space("small")
    st.subheader("Prediction Result", icon=":material/fact_check:")

    if prediction == 1:
        st.success(
            "Based on the entered passenger details, the model predicts this passenger "
            "is **likely to survive**.",
            title="Predicted Outcome: Survived",
            icon=":material/check_circle:",
        )
    else:
        st.error(
            "Based on the entered passenger details, the model predicts this passenger "
            "is **unlikely to survive**.",
            title="Predicted Outcome: Did Not Survive",
            icon=":material/cancel:",
        )

    st.caption(
        f"Evaluated profile: {PCLASS_LABELS[pclass]} · {sex} · Age {age} · "
        f"Siblings/Spouses {sibsp} · Parents/Children {parch} · "
        f"Fare {fare:.2f} · Embarked {embarked}"
    )
    st.caption(
        ":material/info: **Disclaimer:** Predictions are statistical estimates generated "
        "by a machine learning model and are not guaranteed historical outcomes."
    )
else:
    st.caption(
        "Adjust the passenger details above and select **Predict Survival** to generate an estimate.",
        text_alignment="center",
    )

# --- Model Information ---
st.divider(gap="small")
st.subheader("Model Information", icon=":material/model_training:")

info_col1, info_col2, info_col3, info_col4 = st.columns(4, gap="small")

with info_col1:
    with st.container(border=True, height="stretch"):
        st.caption(":material/forest: Algorithm")
        st.markdown("**Random Forest Classifier**")

with info_col2:
    with st.container(border=True, height="stretch"):
        st.caption(":material/verified: Cross-validation accuracy")
        st.markdown("**83.09%**")

with info_col3:
    with st.container(border=True, height="stretch"):
        st.caption(":material/fact_check: Held-out test accuracy")
        st.markdown("**80.45%**")

with info_col4:
    with st.container(border=True, height="stretch"):
        st.caption(":material/dataset: Dataset")
        st.markdown("**Titanic passenger dataset**")

with st.expander("View input features and encoding", icon=":material/data_object:"):
    feature_spec = pd.DataFrame(
        {
            "Order": [1, 2, 3, 4, 5, 6, 7, 8],
            "Feature": FEATURE_COLUMNS,
            "Mapping / Source": [
                "Passenger class (`1`, `2`, or `3`)",
                "Gender (`Male = 0`, `Female = 1`)",
                "Passenger age (`1`–`80`)",
                "Number of siblings/spouses (`0`–`8`)",
                "Number of parents/children (`0`–`6`)",
                "Ticket fare (`>= 0.0`)",
                "`1` if Embarked = `Q`, else `0`",
                "`1` if Embarked = `S`, else `0`",
            ],
        }
    )
    st.table(
        feature_spec,
        border="horizontal",
        hide_index=True,
        alt="Ordered list of the 8 input features and encoding rules used by the Random Forest model",
    )

# --- Footer ---
st.divider(gap="small")
st.caption(
    "Titanic Survival Prediction · Machine Learning Classification Project",
    text_alignment="center",
)
st.caption(
    "Built with Streamlit, scikit-learn, and pandas · Predictions are estimates, not guaranteed historical outcomes.",
    text_alignment="center",
)
