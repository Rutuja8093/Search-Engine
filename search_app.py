
import streamlit as st

from langchain_groq import ChatGroq

from langchain_community.utilities import (
    ArxivAPIWrapper,
    WikipediaAPIWrapper
)

from langchain_community.tools import (
    ArxivQueryRun,
    WikipediaQueryRun,
    DuckDuckGoSearchRun
)

from langchain.agents import create_agent


# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="LangChain Search Chatbot",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# Custom CSS
# --------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .stApp {
        background: #f7f8fb;
    }

    .app-hero {
        padding: 1.6rem 2rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #eef1ff 0%, #e6f7f2 100%);
        border: 1px solid #e2e5f0;
        margin-bottom: 1.4rem;
    }

    .app-hero h1 {
        font-size: 1.9rem;
        margin-bottom: 0.2rem;
        color: #1f2340;
    }

    .app-hero p {
        color: #565b7a;
        font-size: 0.95rem;
        margin: 0;
    }

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e6e8f0;
    }

    section[data-testid="stSidebar"] * {
        color: #2a2d45;
    }

    div[data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 0.4rem 0.2rem;
        margin-bottom: 0.4rem;
        background: #ffffff;
        border: 1px solid #edeef5;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .pill-green {
        background: rgba(28, 168, 128, 0.12);
        color: #1ca880;
        border: 1px solid rgba(28, 168, 128, 0.3);
    }

    .pill-amber {
        background: rgba(214, 140, 0, 0.12);
        color: #a86400;
        border: 1px solid rgba(214, 140, 0, 0.3);
    }

    .tool-chip {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background: #f0f1fb;
        border: 1px solid #dfe1f2;
        color: #4a4d6a;
        font-size: 0.78rem;
        margin-right: 0.4rem;
        margin-bottom: 0.3rem;
    }

    div[data-testid="stChatInput"] textarea {
        background: #ffffff !important;
        color: #22243a !important;
        border-radius: 14px !important;
        border: 1px solid #dcdfec !important;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:

    st.markdown("### ⚙️ Settings")

    api_key = st.text_input(
        "Enter your Groq API key:",
        type="password",
        placeholder="gsk_..."
    )

    st.divider()

    st.markdown("### 🛠️ Tools available")

    st.markdown(
        '<span class="tool-chip">🌐 Web Search</span>'
        '<span class="tool-chip">📖 Wikipedia</span>'
        '<span class="tool-chip">📄 Arxiv</span>',
        unsafe_allow_html=True,
    )

    st.divider()

    if st.button("🗑️ Clear chat", use_container_width=True):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I can search the web, Wikipedia "
                    "and Arxiv. How can I help you?"
                )
            }
        ]

        st.rerun()

    if api_key:

        st.markdown(
            '<span class="status-pill pill-green">'
            '● API key set</span>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<span class="status-pill pill-amber">'
            '● Waiting for API key</span>',
            unsafe_allow_html=True
        )


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.markdown(
    """
    <div class="app-hero">
        <h1>🔎 LangChain — Chat with Search</h1>
        <p>
            Ask anything — this agent can pull live answers from the web,
            Wikipedia, and Arxiv, and reason over them for you.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Chat state and history
# --------------------------------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I can search the web, Wikipedia "
                "and Arxiv. How can I help you?"
            )
        }
    ]


for msg in st.session_state.messages:

    avatar = "🧑" if msg["role"] == "user" else "🔎"

    with st.chat_message(msg["role"], avatar=avatar):
        st.write(msg["content"])


# --------------------------------------------------------------------------
# Agent logic
# --------------------------------------------------------------------------

if api_key:

    try:

        llm = ChatGroq(
            groq_api_key=api_key,
            model="qwen/qwen3.6-27b",
            temperature=0
        )

        wiki_wrapper = WikipediaAPIWrapper(
            top_k_results=1,
            doc_content_chars_max=250
        )

        wiki = WikipediaQueryRun(
            api_wrapper=wiki_wrapper
        )

        arxiv_wrapper = ArxivAPIWrapper(
            top_k_results=1,
            doc_content_chars_max=250
        )

        arxiv = ArxivQueryRun(
            api_wrapper=arxiv_wrapper
        )

        search = DuckDuckGoSearchRun(
            name="Search"
        )

        tools = [
            search,
            arxiv,
            wiki
        ]

        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=(
                "You are a helpful research assistant. "
                "Use the available tools when necessary. "
                "Give clear and concise answers."
            )
        )

        # --------------------------------------------------------------
        # Chat input
        # --------------------------------------------------------------

        if prompt := st.chat_input("What is machine learning?"):

            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": prompt
                }
            )

            with st.chat_message("user", avatar="🧑"):
                st.write(prompt)

            with st.chat_message("assistant", avatar="🔎"):

                placeholder = st.empty()

                placeholder.markdown("▌ Searching...")

                try:

                    response = agent.invoke(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ]
                        }
                    )

                    answer = response["messages"][-1].content

                    placeholder.write(answer)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:

                    placeholder.error(
                        f"Something went wrong: {e}"
                    )

    except Exception as e:

        st.error(
            f"Agent initialization failed: {e}"
        )

else:

    st.info(
        "👈 Enter your Groq API key in the sidebar to get started."
    )
