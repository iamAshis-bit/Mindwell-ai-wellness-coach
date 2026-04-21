# 🧠 MindWell — AI Mental Health & Wellness Coach

> A compassionate, evidence-based AI wellness coach powered by **Claude (Anthropic)** — runs entirely in the browser with **no backend required**.

---

## 🌟 What It Does

MindWell is a mental health AI coach that:

- **Retrieves** grounded answers from a 12-topic knowledge base (anxiety, depression, sleep, stress, mindfulness, nutrition, exercise, relationships, resilience, crisis resources)
- **Remembers** your name and mood scores across a conversation session
- **Routes** queries intelligently — wellness topics, DateTime questions, or casual greetings
- **Tracks mood** visually when you share scores (e.g. "my mood is 6/10")
- **Flags crises** — automatically shows helpline numbers for crisis-related queries
- **Runs in the browser** — a single `index.html` file, no server or Python required

---

## 🗂️ Project Structure

```
mindwell/
├── index.html           # Complete app — Claude-powered, no backend
├── README.md            # This file
│
│── (Original LangGraph version — requires OpenAI key)
├── agent.py             # Core LangGraph agent (KB, State, Nodes, Graph)
├── capstone_streamlit.py  # Streamlit chat UI
├── day13_capstone.ipynb   # Full notebook (all 8 parts, tests, RAGAS eval)
└── requirements.txt     # Python dependencies for the original version
```

---

## 🚀 Quick Start (Browser version)

### 1. Get an Anthropic API key
Sign up free at [console.anthropic.com](https://console.anthropic.com) and create an API key.

### 2. Open the app
Just open `index.html` in any modern browser — no installation needed.

```bash
# Option A: double-click index.html
# Option B: serve locally
npx serve .
# or
python -m http.server 8080
```

### 3. Enter your API key
Paste your `sk-ant-...` key into the setup screen when prompted.
It is stored only in your browser's `localStorage` — never sent anywhere except the Anthropic API.

### 4. Start chatting
Try:
- *"My name is Priya. My mood is 4/10 and I'm feeling very anxious."*
- *"How does exercise help with depression?"*
- *"What time is it and can you schedule a wellness check-in at 8 PM?"*

---

## 🏗️ Architecture (Browser version)

```
User Message
     │
     ▼
[System Prompt]  ← Knowledge base + routing rules + datetime + user context
     │
     ▼
[Claude API]  ← claude-haiku-4-5 (fast, cost-effective)
     │
     ▼
[JS post-processing]  ← extract name, mood score, crisis keywords
     │
     ▼
[UI update]  ← render reply, update mood chart, show crisis banner if needed
```

---

## 📚 Knowledge Base (12 Topics)

| Topic | Coverage |
|---|---|
| Understanding Anxiety | Types, symptoms, CBT, breathing techniques |
| Depression Awareness | MDD, bipolar, treatments, lifestyle |
| Mindfulness & Meditation | MBSR, breath awareness, body scan, apps |
| Sleep Hygiene | Sleep schedule, blue light, 4-7-8 breathing |
| Stress Management | Cortisol, Eisenhower Matrix, nature exposure |
| Building Emotional Resilience | DBT TIPP, self-compassion, post-traumatic growth |
| Healthy Relationships & Boundaries | Attachment styles, NVC, toxic patterns |
| Nutrition & Mental Health | Gut-brain axis, Mediterranean diet, omega-3s |
| Exercise & Mental Health | BDNF, 150 min/week, Blumenthal study |
| When to Seek Professional Help | Psychiatrist vs psychologist, teletherapy |
| Mood Tracking & Journaling | Gratitude, CBT thought records, Pennebaker method |
| Crisis Resources & Safety | Global helplines, safety planning |

---

## 🔑 Key Features

- **Zero dependencies** — pure HTML + CSS + vanilla JS
- **Sliding context window** — last 14 messages sent per request
- **Name extraction** — "My name is..." remembered for the session
- **Mood score extraction** — "my mood is 4/10" triggers mood pip chart
- **Crisis detection** — helpline banner shown automatically
- **DateTime awareness** — current date/time injected into system prompt
- **Dark mode** — respects system preference via `prefers-color-scheme`
- **Mobile responsive** — works on phones

---

## 🐍 Original Python Version (LangGraph + OpenAI)

The original capstone project uses:

```bash
pip install langchain langchain-openai langgraph chromadb sentence-transformers streamlit openai ragas datasets
export OPENAI_API_KEY="sk-..."
streamlit run capstone_streamlit.py
```

See `agent.py` and `day13_capstone.ipynb` for the full LangGraph implementation with ChromaDB vector search, faithfulness self-evaluation, and RAGAS scoring.

---

## ⚠️ Disclaimer

MindWell is an AI support tool for **educational purposes only**. It is **not a substitute** for professional mental health care. If you are in crisis, please contact:

- 🇮🇳 **India**: iCall **9152987821** | Vandrevala Foundation **1860-2662-345** | Emergency **112**
- 🇺🇸 **US**: 988 Suicide & Crisis Lifeline — call or text **988**
- 🇬🇧 **UK**: Samaritans **116 123**
- 🇦🇺 **Australia**: Lifeline **13 11 14**

---

## 📄 License

MIT License — free to use and adapt with attribution.
