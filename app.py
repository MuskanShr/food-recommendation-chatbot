"""
app.py
------
FoodByte AI Chatbot — Food Recommendation System
Built with: Streamlit + TF-IDF + Cosine Similarity
No external API — runs 100% locally
"""

import streamlit as st
from recommender import FoodRecommend

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FoodByte AI",
    page_icon="🍔",
    layout="wide"
)

# ── CUSTOM CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #FFFAF6; }

    /* Chat messages */
    .stChatMessage { border-radius: 12px; margin-bottom: 8px; }

    /* Food card */
    .food-card {
        background: white;
        border: 1px solid #F0E8DF;
        border-radius: 14px;
        padding: 16px 18px;
        margin: 8px 0;
        border-left: 4px solid #FF6B2B;
    }
    .food-name {
        font-size: 18px;
        font-weight: 700;
        color: #2D1A0E;
        margin-bottom: 4px;
    }
    .food-desc {
        font-size: 14px;
        color: #8A6A54;
        margin-bottom: 8px;
    }
    .food-meta {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }
    .food-tag {
        background: #FFE4CC;
        color: #B84500;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 500;
    }
    .food-price {
        background: #FF6B2B;
        color: white;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .food-cal {
        background: #B5EAD7;
        color: #0A5E30;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 500;
    }

    /* Quick prompts */
    .stButton button {
        background: white;
        border: 1.5px solid #F0E8DF;
        border-radius: 999px;
        color: #8A6A54;
        font-size: 13px;
        padding: 4px 14px;
        transition: all 0.2s;
    }
    .stButton button:hover {
        border-color: #FF6B2B;
        color: #FF6B2B;
    }

    /* Header */
    .header-box {
        background: linear-gradient(135deg, #FF6B2B, #FFB347);
        border-radius: 16px;
        padding: 24px 28px;
        color: white;
        margin-bottom: 20px;
    }
    .header-title {
        font-size: 28px;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .header-sub {
        font-size: 15px;
        opacity: 0.88;
    }

    /* Score bar */
    .score-bar {
        background: #FFF0E6;
        border-radius: 999px;
        height: 6px;
        margin-top: 8px;
    }
    .score-fill {
        background: #FF6B2B;
        border-radius: 999px;
        height: 6px;
    }
</style>
""", unsafe_allow_html=True)


# ── LOAD RECOMMENDER ───────────────────────────────────────────────────────────
@st.cache_resource
def load_recommender():
    """
    Cache the recommender so it loads only once
    TF-IDF matrix is built once and reused for all queries
    """
    return FoodRecommend("food_data.json")

recommender = load_recommender()


# ── SESSION STATE — Chat History ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "input_trigger" not in st.session_state:
    st.session_state.input_trigger = ""


# ── HELPER FUNCTION — Format food card as HTML ────────────────────────────────
def render_food_card(food):
    """Renders a single food recommendation as a styled HTML card"""
    score_pct = int(food['score'] * 100 * 3)  # scale up for visibility
    score_pct = min(score_pct, 100)            # cap at 100%

    return f"""
    <div class="food-card">
        <div class="food-name">{food['emoji']}  {food['name']}</div>
        <div class="food-desc">{food['description']}</div>
        <div class="food-meta">
            <span class="food-price">Rs. {food['price']}</span>
            <span class="food-tag">{food['flavour']}</span>
            <span class="food-tag">{food['cuisine']}</span>
            <span class="food-tag">{food['category']}</span>
            <span class="food-cal">{food['calories']} kcal</span>
        </div>
        <div class="score-bar">
            <div class="score-fill" style="width:{score_pct}%"></div>
        </div>
        <div style="font-size:11px;color:#B89A80;margin-top:4px">
            Match score: {food['score']}
        </div>
    </div>
    """


# ── HELPER FUNCTION — Generate bot response ───────────────────────────────────
def get_bot_response(user_input):
    """
    Takes user message → runs through recommender → returns formatted response
    """
    user_lower = user_input.lower()

    # ── Handle greetings ──────────────────────────────────────────────────
    greetings = ["hi", "hello", "hey", "hola", "namaste"]
    if any(g in user_lower for g in greetings):
        return {
            "type": "text",
            "text": "👋 Hey there! I'm **FoodByte AI** — your personal food recommender!\n\nTell me what you're craving right now. You can say things like:\n- *'I want something spicy and crispy'*\n- *'Give me something sweet for dessert'*\n- *'Something light and healthy'*\n\nWhat sounds good today? 😋"
        }

    # ── Handle thanks ─────────────────────────────────────────────────────
    thanks = ["thanks", "thank you", "great", "awesome", "perfect"]
    if any(t in user_lower for t in thanks):
        return {
            "type": "text",
            "text": "😊 Happy to help! Enjoy your meal! Want me to suggest something else?"
        }

    # ── Handle category browsing ──────────────────────────────────────────
    categories = recommender.get_all_categories()
    for cat in categories:
        if cat.lower() in user_lower:
            items = recommender.get_by_categories(cat, top_n=3)
            return {
                "type": "category",
                "category": cat,
                "items": items
            }

    # ── Default: run TF-IDF recommendation ────────────────────────────────
    results = recommender.recommend(user_input, top_n=3)

    if not results or results[0]["score"] == 0:
        return {
            "type": "text",
            "text": "🤔 Hmm, I couldn't find a great match for that. Try describing the flavour or type — like *spicy, sweet, sour, crispy, light, heavy, soup, rice, noodles* etc."
        }

    return {
        "type": "recommendations",
        "items": results,
        "query": user_input
    }


# ── LAYOUT ────────────────────────────────────────────────────────────────────
col_chat, col_sidebar = st.columns([2, 1])

# ──────────────────────────────────────────────────────────────────────────────
# LEFT COLUMN — Chat Interface
# ──────────────────────────────────────────────────────────────────────────────
with col_chat:

    # Header
    st.markdown("""
    <div class="header-box">
        <div class="header-title">🍔 FoodByte AI</div>
        <div class="header-sub">Tell me what you're craving — I'll find the perfect dish!</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Quick start prompts ───────────────────────────────────────────────
    st.markdown("**Quick prompts — click to try:**")
    quick_prompts = [
        "🌶️ Spicy and crispy",
        "🍋 Sour and tangy",
        "🍫 Sweet dessert",
        "🥗 Light and healthy",
        "🍜 Hot soup noodles",
        "🍔 Fast food",
    ]

    cols = st.columns(3)
    for i, prompt in enumerate(quick_prompts):
        with cols[i % 3]:
            if st.button(prompt, key=f"quick_{i}"):
                st.session_state.input_trigger = prompt

    st.divider()

    # ── Chat history display ──────────────────────────────────────────────
    for message in st.session_state.messages:

        if message["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(message["content"])

        else:
            with st.chat_message("assistant", avatar="🍔"):
                response = message["content"]

                if response["type"] == "text":
                    st.markdown(response["text"])

                elif response["type"] == "recommendations":
                    st.markdown(f"Here are my top picks for **'{response['query']}'** 🍽️")
                    for food in response["items"]:
                        st.markdown(render_food_card(food), unsafe_allow_html=True)

                elif response["type"] == "category":
                    st.markdown(f"Here are some **{response['category']}** options 👇")
                    for food in response["items"]:
                        st.markdown(render_food_card(food), unsafe_allow_html=True)

    # ── Chat input ────────────────────────────────────────────────────────
    # Handle quick prompt trigger
    default_input = st.session_state.input_trigger
    st.session_state.input_trigger = ""

    user_input = st.chat_input(
        "What are you craving today? (e.g. spicy chicken, sweet dessert...)"
    )

    # Use quick prompt if button was clicked
    if default_input and not user_input:
        user_input = default_input

    # ── Process input ─────────────────────────────────────────────────────
    if user_input:
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # Get bot response
        response = get_bot_response(user_input)

        # Add bot response to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        # Rerun to display new messages
        st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
# RIGHT COLUMN — Sidebar Info
# ──────────────────────────────────────────────────────────────────────────────
with col_sidebar:

    st.markdown("### 📊 Knowledge Base")
    st.metric("Total Food Items", len(recommender.df))
    st.metric("Categories", len(recommender.get_all_categories()))
    st.metric("Cuisines", len(recommender.get_all_cuisines()))

    st.divider()

    # Browse by category
    st.markdown("### 🗂️ Browse by Category")
    for cat in recommender.get_all_categories():
        if st.button(f"  {cat}", key=f"cat_{cat}", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": f"Show me {cat} options"
            })
            response = get_bot_response(f"Show me {cat} options")
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })
            st.rerun()

    st.divider()

    # Browse by cuisine
    st.markdown("### 🌍 Browse by Cuisine")
    for cuisine in recommender.get_all_cuisines():
        st.markdown(f"- {cuisine}")

    st.divider()

    # How it works
    st.markdown("### ⚙️ How it works")
    st.markdown("""
    1. Your craving is converted to a **TF-IDF vector**
    2. **Cosine similarity** compares it against all food items
    3. Top 3 matches are returned
    4. **No API needed** — runs 100% locally!
    """)

    # Clear chat button
    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
