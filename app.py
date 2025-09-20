import streamlit as st
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from collections import defaultdict

class FastShoppingPredictor:
    def __init__(self):
        self.rules = None

    def train(self, shopping_sessions):
        all_items = set()
        for session in shopping_sessions:
            all_items.update(session)

        df = pd.DataFrame([
            {item: (item in session) for item in all_items}
            for session in shopping_sessions
        ])

        frequent = apriori(df, min_support=0.2, use_colnames=True)
        if len(frequent) > 0:
            self.rules = association_rules(frequent, metric="confidence", min_threshold=0.4)
        else:
            self.rules = pd.DataFrame()

    def predict_for_session(self, current_session, top_k=5):
        if self.rules is None or len(self.rules) == 0:
            return ["bread", "eggs", "cheese", "butter", "milk"][:top_k]

        predictions = defaultdict(float)
        current_set = set(current_session)

        for _, rule in self.rules.iterrows():
            antecedent = set(rule['antecedents'])
            consequent = list(rule['consequents'])[0]

            if antecedent.issubset(current_set) and consequent not in current_set:
                predictions[consequent] += rule['confidence']

        if not predictions:
            return ["bread", "eggs", "cheese", "butter", "milk"][:top_k]

        sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        return [item for item, score in sorted_preds[:top_k]]

if 'model' not in st.session_state:
    st.session_state.model = FastShoppingPredictor()
    st.session_state.current_session = []
    st.session_state.session_history = [
        ['milk', 'bread', 'eggs'],
        ['milk', 'bread', 'butter'],
        ['milk', 'eggs', 'cheese'],
        ['bread', 'eggs', 'butter'],
        ['milk', 'bread', 'eggs', 'butter'],
        ['chicken', 'rice', 'vegetables'],
        ['chicken', 'rice', 'sauce'],
        ['rice', 'vegetables', 'sauce'],
        ['chicken', 'vegetables', 'sauce'],
        ['pasta', 'cheese', 'sauce'],
        ['pasta', 'cheese', 'herbs'],
        ['cheese', 'sauce', 'herbs'],
        ['pasta', 'sauce', 'herbs'],
        ['coffee', 'milk', 'sugar'],
        ['coffee', 'sugar', 'cookies'],
        ['milk', 'sugar', 'cookies'],
        ['coffee', 'milk', 'cookies']
    ]

def train_model():
    sessions = st.session_state.session_history
    if st.session_state.current_session:
        sessions.append(st.session_state.current_session)
    st.session_state.model.train(sessions)

# Streamlit UI
st.title("🛒 Smart Shopping Assistant")
st.markdown("**AI-powered suggestions based on your shopping patterns**")

train_model()

st.header("Current Shopping Session")
col1, col2 = st.columns([3, 1])

with col1:
    new_item = st.text_input("Add item to session:", placeholder="e.g., milk")

with col2:
    if st.button("Add Item"):
        if new_item.strip():
            st.session_state.current_session.append(new_item.strip().lower())
            st.success(f"Added {new_item}!")
            st.rerun()

if st.session_state.current_session:
    st.write("**Items in cart:**")
    st.write(", ".join([item.title() for item in st.session_state.current_session]))
else:
    st.write("*No items in session yet*")

st.header("🎯 Smart Suggestions")
if st.session_state.current_session:
    suggestions = st.session_state.model.predict_for_session(st.session_state.current_session, top_k=5)

    for i, item in enumerate(suggestions, 1):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.write(f"{i}. **{item.title()}**")
        with col2:
            if st.button(f"Add", key=f"add_{item}"):
                st.session_state.current_session.append(item)
                st.success(f"Added {item}!")
                st.rerun()
else:
    st.info("Add items to get personalized suggestions!")

st.header("Session Controls")
col1, col2 = st.columns(2)

with col1:
    if st.button("Complete Session"):
        if st.session_state.current_session:
            st.session_state.session_history.append(st.session_state.current_session.copy())
            st.session_state.current_session = []
            st.success("Session completed!")
            st.rerun()

with col2:
    if st.button("Clear Current Session"):
        st.session_state.current_session = []
        st.rerun()

st.header("📋 Shopping History")
st.write(f"**{len(st.session_state.session_history)} completed sessions**")

with st.expander("View Session History"):
    for i, session in enumerate(st.session_state.session_history[-10:], 1):
        st.write(f"**Session {i}:** {', '.join([item.title() for item in session])}")

if hasattr(st.session_state.model, 'rules') and st.session_state.model.rules is not None and len(st.session_state.model.rules) > 0:
    with st.expander("🧠 Model Insights"):
        st.write(f"**Found {len(st.session_state.model.rules)} association rules**")

        top_rules = st.session_state.model.rules.nlargest(5, 'confidence')
        for _, rule in top_rules.iterrows():
            antecedent = ', '.join(rule['antecedents'])
            consequent = ', '.join(rule['consequents'])
            st.write(f"**{antecedent}** → **{consequent}** (confidence: {rule['confidence']:.2f})")

st.markdown("---")
st.caption("Built with Streamlit • Powered by Association Rules Learning")