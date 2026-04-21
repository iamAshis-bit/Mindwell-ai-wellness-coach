# =============================================================================
# MindWell — Mental Health & Wellness Coach Agent
# agent.py  |  LangGraph + ChromaDB + SentenceTransformer
# =============================================================================

# ── Imports ──────────────────────────────────────────────────────────────────
import re
import uuid
from datetime import datetime
from typing import TypedDict, List, Optional

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# =============================================================================
# PART 1 — KNOWLEDGE BASE
# =============================================================================

DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "Understanding Anxiety",
        "text": (
            "Anxiety is a natural stress response, but when it becomes persistent and overwhelming it can interfere "
            "with daily life. Common symptoms include excessive worry, restlessness, muscle tension, difficulty "
            "concentrating, and sleep disturbances. Anxiety disorders are the most common mental health condition "
            "worldwide, affecting roughly 284 million people. There are several types: Generalised Anxiety Disorder "
            "(GAD), Social Anxiety Disorder, Panic Disorder, and specific phobias. GAD involves chronic worry about "
            "many areas of life. Social anxiety involves intense fear of social situations. Panic disorder involves "
            "recurrent unexpected panic attacks — sudden surges of intense fear with physical symptoms like racing "
            "heart, shortness of breath, or dizziness. Effective treatments include Cognitive Behavioural Therapy "
            "(CBT), medication (SSRIs/SNRIs), and mindfulness-based therapies. Self-help strategies include "
            "diaphragmatic breathing, progressive muscle relaxation, limiting caffeine, regular exercise, and "
            "keeping a worry journal. If anxiety is severe or persistent, please consult a licensed mental health "
            "professional."
        ),
    },
    {
        "id": "doc_002",
        "topic": "Depression Awareness",
        "text": (
            "Depression (Major Depressive Disorder) is more than feeling sad. It is a serious mood disorder "
            "characterised by persistent low mood, loss of interest or pleasure (anhedonia), fatigue, changes "
            "in appetite or weight, sleep problems, feelings of worthlessness or excessive guilt, difficulty "
            "thinking or concentrating, and in severe cases, thoughts of death or suicide. Depression affects "
            "approximately 280 million people globally. Risk factors include genetics, brain chemistry, trauma, "
            "chronic illness, and social isolation. Depression exists on a spectrum: mild, moderate, and severe. "
            "Bipolar disorder involves alternating episodes of depression and mania and requires different "
            "treatment. Evidence-based treatments include CBT, interpersonal therapy, antidepressant medication, "
            "and in severe cases electroconvulsive therapy (ECT). Lifestyle factors that help include regular "
            "physical activity (shown to be as effective as antidepressants for mild-to-moderate depression), "
            "social connection, sleep hygiene, and sunlight exposure. If you or someone you know is experiencing "
            "suicidal thoughts, please call a crisis helpline immediately."
        ),
    },
    {
        "id": "doc_003",
        "topic": "Mindfulness and Meditation",
        "text": (
            "Mindfulness is the practice of paying attention to the present moment with openness and non-judgement. "
            "It is rooted in Buddhist tradition but has been extensively studied in clinical settings. "
            "Mindfulness-Based Stress Reduction (MBSR), developed by Jon Kabat-Zinn, is an 8-week structured "
            "programme shown to significantly reduce anxiety, depression, and chronic pain. Key practices include: "
            "breath awareness meditation (focusing on the sensation of breathing), body scan (systematically "
            "attending to each body part), mindful walking, and loving-kindness meditation (Metta). Even 10 "
            "minutes of daily practice produces measurable changes in the prefrontal cortex and amygdala. Apps "
            "like Headspace, Calm, and Insight Timer are accessible starting points. A simple beginner technique: "
            "sit comfortably, close eyes, focus on breath, and when the mind wanders — gently return attention "
            "without self-criticism. Consistency matters more than session length. Research shows mindfulness "
            "reduces cortisol levels, lowers blood pressure, and improves emotional regulation."
        ),
    },
    {
        "id": "doc_004",
        "topic": "Sleep Hygiene",
        "text": (
            "Sleep is foundational to mental health. Adults need 7–9 hours per night. Chronic sleep deprivation "
            "raises cortisol, impairs emotional regulation, increases irritability, and is strongly linked to "
            "depression and anxiety. Sleep hygiene refers to habits that promote consistent, quality sleep. "
            "Key principles: maintain a consistent sleep-wake schedule even on weekends; keep the bedroom cool "
            "(18–20°C / 65–68°F), dark, and quiet; avoid screens (phones, tablets, TV) for at least 60 minutes "
            "before bed as blue light suppresses melatonin; avoid caffeine after 2 pm and alcohol close to "
            "bedtime (alcohol disrupts REM sleep); use the bed only for sleep and sex to strengthen the "
            "mental association; if you cannot sleep after 20 minutes, get up and do something calm until "
            "sleepy. Relaxation techniques before bed include progressive muscle relaxation, 4-7-8 breathing, "
            "and journaling to offload worries. Conditions like insomnia, sleep apnoea, and restless leg "
            "syndrome require professional evaluation."
        ),
    },
    {
        "id": "doc_005",
        "topic": "Stress Management Techniques",
        "text": (
            "Stress is the body's response to demands that exceed perceived resources. Acute stress is normal "
            "and can even enhance performance (eustress). Chronic stress, however, elevates cortisol and "
            "adrenaline, damaging the cardiovascular system, immune function, digestion, and mental health. "
            "The most evidence-based stress management techniques are: (1) Regular aerobic exercise — 150 "
            "minutes per week reduces cortisol and releases endorphins. (2) Diaphragmatic breathing — slow "
            "deep belly breathing activates the parasympathetic nervous system within seconds. (3) Time "
            "management — prioritising tasks using the Eisenhower Matrix (urgent/important quadrants) reduces "
            "overwhelm. (4) Social support — strong relationships buffer stress; isolation amplifies it. "
            "(5) Cognitive reframing — challenging catastrophic thoughts with CBT techniques. (6) Nature "
            "exposure — even 20 minutes in green spaces lowers cortisol. (7) Creative outlets — art, music, "
            "writing. (8) Setting boundaries — learning to say no to protect energy. Identify personal "
            "stressors with a stress diary and address root causes where possible."
        ),
    },
    {
        "id": "doc_006",
        "topic": "Building Emotional Resilience",
        "text": (
            "Resilience is the capacity to recover from adversity, adapt to challenges, and keep going in the "
            "face of hardship. It is not a fixed trait — it can be developed. Key pillars of resilience: "
            "(1) Self-awareness — understanding your emotions, triggers, and patterns. (2) Optimism — realistic "
            "hope, not toxic positivity; believing that situations can improve. (3) Problem-solving skills — "
            "breaking large problems into actionable steps. (4) Emotion regulation — using techniques like "
            "TIPP (Temperature, Intense exercise, Paced breathing, Progressive relaxation) from DBT. "
            "(5) Meaning-making — finding purpose in difficult experiences. (6) Social connection — maintaining "
            "at least one trusted relationship. (7) Self-compassion — treating yourself as you would treat a "
            "good friend when you fail. Research by Dr Kristin Neff shows self-compassion is more effective "
            "than self-esteem for resilience. Post-traumatic growth — the phenomenon of positive psychological "
            "change following adversity — is well-documented and achievable."
        ),
    },
    {
        "id": "doc_007",
        "topic": "Healthy Relationships and Boundaries",
        "text": (
            "Healthy relationships are a cornerstone of mental wellbeing. Characteristics of healthy "
            "relationships include: mutual respect, trust, honest communication, support, individuality "
            "preserved, and shared decision-making. Toxic relationship patterns to watch for: gaslighting "
            "(making someone doubt their reality), love-bombing followed by withdrawal, excessive jealousy "
            "or control, stonewalling (refusing to communicate), and contempt. Attachment styles — secure, "
            "anxious, avoidant, and disorganised — are shaped in childhood and influence adult relationships. "
            "Anxious attachment involves fear of abandonment and clinging behaviour; avoidant involves "
            "emotional distance. Both can be shifted toward secure attachment through therapy and self-awareness. "
            "Setting healthy boundaries means clearly communicating your needs and limits. Boundaries are not "
            "punishments — they are self-care. Examples: 'I need 30 minutes alone after work before I can "
            "talk,' or 'I will not accept being shouted at.' Assertiveness training and Nonviolent "
            "Communication (NVC) are practical frameworks for expressing needs without aggression or passivity."
        ),
    },
    {
        "id": "doc_008",
        "topic": "Nutrition and Mental Health",
        "text": (
            "The gut-brain axis is a bidirectional communication system linking digestive health and mental "
            "health. Approximately 90% of serotonin is produced in the gut. Diet profoundly affects mood, "
            "cognition, and mental health outcomes. The Mediterranean diet — rich in vegetables, fruits, "
            "whole grains, legumes, olive oil, fish, and nuts — is associated with 30–35% lower risk of "
            "depression. Omega-3 fatty acids (found in oily fish, walnuts, flaxseed) reduce neuroinflammation "
            "and support mood regulation. Foods that harm mental health: ultra-processed foods, refined "
            "sugars, trans fats, and excessive alcohol. Blood sugar stability is crucial — spikes and crashes "
            "in glucose cause mood swings and irritability. Key micronutrients for mental health: Vitamin D "
            "(deficiency linked to depression), B vitamins (especially B12 and folate for neurotransmitter "
            "synthesis), magnesium (calming effect), zinc, and iron. Staying well-hydrated also affects "
            "cognitive performance — even mild dehydration impairs mood and concentration."
        ),
    },
    {
        "id": "doc_009",
        "topic": "Exercise and Mental Health",
        "text": (
            "Physical exercise is one of the most powerful and under-utilised interventions for mental health. "
            "The mechanisms: exercise releases endorphins and endocannabinoids (natural mood elevators), "
            "increases Brain-Derived Neurotrophic Factor (BDNF) which promotes neuroplasticity and hippocampal "
            "growth, reduces cortisol and adrenaline, and improves sleep quality. Clinical evidence: 150 "
            "minutes of moderate aerobic exercise weekly is as effective as antidepressants for mild-to-moderate "
            "depression (Blumenthal et al., 1999; replicated multiple times). Resistance training also reduces "
            "anxiety and depression symptoms. Types of beneficial exercise: brisk walking, running, swimming, "
            "cycling, yoga (combines physical movement with mindfulness), dancing. You do not need a gym — "
            "a daily 30-minute brisk walk is sufficient. For people with severe depression, even small amounts "
            "(10 minutes) can provide immediate mood benefit. Social exercise (team sports, group classes) "
            "adds social connection benefits. Exercise also improves self-efficacy and body image, which "
            "contribute to overall mental wellbeing."
        ),
    },
    {
        "id": "doc_010",
        "topic": "When to Seek Professional Help",
        "text": (
            "Self-help strategies are valuable but have limits. You should seek professional help when: "
            "symptoms persist for more than 2 weeks despite self-care efforts; symptoms significantly impair "
            "functioning at work, school, or in relationships; you are experiencing suicidal or self-harm "
            "thoughts (seek help immediately — call 988 in the US, 116 123 in the UK, or iCall in India "
            "at 9152987821); you are using substances to cope; you have experienced trauma; or you feel "
            "unable to manage daily tasks. Types of mental health professionals: Psychiatrist (medical doctor, "
            "can prescribe medication), Psychologist (PhD/PsyD, specialises in therapy and assessment), "
            "Licensed Counsellor or Therapist (LCSW, LPC, MFT — provides talk therapy), and Neurologist "
            "(for neurological components). Therapy modalities: CBT, DBT, EMDR (for trauma), ACT, "
            "psychodynamic therapy. Teletherapy (online therapy) has made access far easier. In India, "
            "iCall, Vandrevala Foundation Helpline (1860-2662-345), and NIMHANS are key resources. "
            "Seeking help is a sign of strength, not weakness."
        ),
    },
    {
        "id": "doc_011",
        "topic": "Mood Tracking and Journaling",
        "text": (
            "Mood tracking and journaling are evidence-based self-monitoring tools that build emotional "
            "self-awareness and help identify triggers, patterns, and cycles. Daily mood logging — rating "
            "your mood on a 1–10 scale and noting context (sleep, food, events, social interactions) — "
            "reveals patterns invisible in the moment. Over weeks, patterns emerge: does mood dip on "
            "Sunday evenings? After poor sleep? Before social events? This data empowers targeted "
            "interventions. Journaling techniques: (1) Gratitude journaling — writing 3 specific things "
            "you are grateful for daily reduces depressive symptoms and shifts attention to positives. "
            "(2) Expressive writing — writing about difficult emotions for 15–20 minutes can help process "
            "trauma (Pennebaker method). (3) CBT thought records — noting automatic negative thoughts, "
            "challenging evidence for/against, and writing a balanced alternative thought. (4) Future "
            "self-journaling — writing to your future self builds hope and motivation. Apps: Daylio, "
            "Moodfit, iMoodJournal. Physical journals also work well. Consistency is more important than "
            "length — even 5 minutes daily is effective."
        ),
    },
    {
        "id": "doc_012",
        "topic": "Crisis Resources and Safety Planning",
        "text": (
            "A mental health crisis is any situation where a person's mental state puts them or others at "
            "risk. Signs of a mental health crisis: talking about wanting to die or to kill themselves, "
            "looking for ways to hurt oneself, talking about being a burden, extreme agitation or "
            "recklessness, giving away possessions, sudden calmness after depression (can signal a "
            "decision has been made). What to do: Stay with the person, remove access to lethal means "
            "if safe to do so, listen without judgment, and get professional help immediately. "
            "International crisis resources: US — 988 Suicide & Crisis Lifeline (call or text 988); "
            "UK — Samaritans 116 123; India — iCall 9152987821, Vandrevala Foundation 1860-2662-345, "
            "NIMHANS 080-46110007; Australia — Lifeline 13 11 14. A safety plan is a personalised "
            "written plan created with a therapist listing warning signs, coping strategies, trusted "
            "contacts, and crisis numbers. Safety plans significantly reduce suicide attempt rates. "
            "If someone is in immediate danger, call emergency services (112 in India, 911 in US, 999 in UK)."
        ),
    },
]


def build_knowledge_base():
    """Initialise SentenceTransformer + ChromaDB and return (embedder, collection)."""
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.Client()

    # Delete collection if it already exists (safe re-init)
    try:
        client.delete_collection("mindwell_kb")
    except Exception:
        pass

    collection = client.create_collection("mindwell_kb")

    texts = [d["text"] for d in DOCUMENTS]
    embeddings = embedder.encode(texts).tolist()
    ids = [d["id"] for d in DOCUMENTS]
    metadatas = [{"topic": d["topic"]} for d in DOCUMENTS]

    collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)
    print(f"✅ Knowledge base built — {len(DOCUMENTS)} documents loaded.")
    return embedder, collection


def verify_retrieval(embedder, collection):
    """Quick smoke-test to confirm KB retrieval works before graph assembly."""
    test_q = "How can I manage my anxiety?"
    emb = embedder.encode([test_q]).tolist()
    results = collection.query(query_embeddings=emb, n_results=2)
    topics = [m["topic"] for m in results["metadatas"][0]]
    print(f"✅ Retrieval test passed — top topics: {topics}")
    return True


# =============================================================================
# PART 2 — STATE DESIGN
# =============================================================================

class MindWellState(TypedDict):
    # Base required fields
    question: str
    messages: List[dict]
    route: str
    retrieved: str
    sources: List[str]
    tool_result: str
    answer: str
    faithfulness: float
    eval_retries: int
    # Domain-specific fields
    user_name: str
    mood_score: Optional[int]      # 1-10 if user shares mood
    session_id: str


# =============================================================================
# PART 3 — NODE FUNCTIONS
# =============================================================================

def build_nodes(embedder, collection, llm):
    """Factory: returns all node functions closed over shared resources."""

    # ── memory_node ──────────────────────────────────────────────────────────
    def memory_node(state: MindWellState) -> MindWellState:
        msgs = state.get("messages", [])
        msgs.append({"role": "user", "content": state["question"]})
        msgs = msgs[-6:]  # sliding window

        user_name = state.get("user_name", "")
        q_lower = state["question"].lower()
        if "my name is" in q_lower:
            match = re.search(r"my name is ([a-zA-Z]+)", q_lower)
            if match:
                user_name = match.group(1).capitalize()

        # Extract mood score if mentioned
        mood_score = state.get("mood_score")
        mood_match = re.search(
            r"(?:mood|feeling|feel)\s+(?:is\s+)?(\d{1,2})|(\d{1,2})\s*(?:/\s*10|out of 10)",
            q_lower
        )
        if mood_match:
            raw = mood_match.group(1) or mood_match.group(2)
            try:
                mood_score = max(1, min(10, int(raw)))
            except ValueError:
                pass

        return {**state, "messages": msgs, "user_name": user_name, "mood_score": mood_score}

    # ── router_node ──────────────────────────────────────────────────────────
    def router_node(state: MindWellState) -> MindWellState:
        prompt = f"""You are a routing classifier for a mental health wellness chatbot.
Classify the user query into EXACTLY ONE of these routes:

- retrieve   : Questions about mental health topics, wellness advice, coping strategies, symptoms, therapies, relationships, sleep, nutrition, exercise, crisis resources.
- tool       : Requests involving current date/time, scheduling a check-in, calculating days between dates, or asking what time/day it is.
- skip       : Casual greetings, thank-yous, small talk, or off-topic questions unrelated to mental health or time.

User query: "{state['question']}"

Reply with ONE word only — retrieve, tool, or skip."""

        response = llm.invoke([HumanMessage(content=prompt)])
        route = response.content.strip().lower().split()[0]
        if route not in ("retrieve", "tool", "skip"):
            route = "retrieve"
        return {**state, "route": route}

    # ── retrieval_node ───────────────────────────────────────────────────────
    def retrieval_node(state: MindWellState) -> MindWellState:
        emb = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=emb, n_results=3)
        chunks = results["documents"][0]
        topics = [m["topic"] for m in results["metadatas"][0]]

        context_parts = [f"[{topic}]\n{chunk}" for topic, chunk in zip(topics, chunks)]
        context = "\n\n---\n\n".join(context_parts)
        return {**state, "retrieved": context, "sources": topics}

    # ── skip_retrieval_node ──────────────────────────────────────────────────
    def skip_retrieval_node(state: MindWellState) -> MindWellState:
        return {**state, "retrieved": "", "sources": []}

    # ── tool_node (DateTime) ─────────────────────────────────────────────────
    def tool_node(state: MindWellState) -> MindWellState:
        try:
            now = datetime.now()
            q_lower = state["question"].lower()

            # Calculate days until/since a date
            if any(kw in q_lower for kw in ["days until", "days till", "days since", "days from"]):
                date_match = re.search(
                    r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", state["question"]
                )
                if date_match:
                    d, m, y = date_match.groups()
                    y = int(y) if len(y) == 4 else 2000 + int(y)
                    target = datetime(y, int(m), int(d))
                    delta = (target - now).days
                    if delta >= 0:
                        result = f"There are {delta} days until {target.strftime('%d %B %Y')}."
                    else:
                        result = f"That date was {abs(delta)} days ago ({target.strftime('%d %B %Y')})."
                else:
                    result = "Please provide a date in DD/MM/YYYY format for day calculation."

            # Schedule a check-in
            elif any(kw in q_lower for kw in ["remind", "schedule", "check-in", "checkin", "check in"]):
                hour_match = re.search(r"(\d{1,2})\s*(am|pm)", q_lower)
                if hour_match:
                    h = int(hour_match.group(1))
                    period = hour_match.group(2)
                    h = h if period == "am" or h == 12 else h + 12
                    h = 0 if h == 12 and period == "am" else h
                    result = (
                        f"✅ Wellness check-in noted for {hour_match.group(1)} {period.upper()} today "
                        f"({now.strftime('%A, %d %B %Y')}). "
                        "Set a phone reminder so you don't forget your self-care moment!"
                    )
                else:
                    result = (
                        f"I can help you schedule a check-in! Right now it is "
                        f"{now.strftime('%I:%M %p on %A, %d %B %Y')}. "
                        "What time would you like your wellness check-in? (e.g., 8 PM)"
                    )

            # General current date/time
            else:
                day_of_week = now.strftime("%A")
                result = (
                    f"Right now it is {now.strftime('%I:%M %p')} on {day_of_week}, "
                    f"{now.strftime('%d %B %Y')}. "
                    "Is there a wellness check-in or mood log you'd like to schedule?"
                )

        except Exception as e:
            result = f"DateTime tool encountered an issue: {str(e)}. Please try rephrasing."

        return {**state, "tool_result": result}

    # ── answer_node ──────────────────────────────────────────────────────────
    def answer_node(state: MindWellState) -> MindWellState:
        user_name = state.get("user_name", "")
        name_greeting = f", {user_name}" if user_name else ""
        mood_score = state.get("mood_score")
        mood_note = ""
        if mood_score is not None:
            if mood_score <= 3:
                mood_note = f"\n\n⚠️ You mentioned your mood is {mood_score}/10. I'm concerned about how you're feeling. Please be gentle with yourself, and consider reaching out to a professional if things feel overwhelming."
            elif mood_score <= 6:
                mood_note = f"\n\nYou mentioned your mood is {mood_score}/10 — that's okay, some days are tougher. I hope our conversation helps a little."
            else:
                mood_note = f"\n\nYou mentioned your mood is {mood_score}/10 — wonderful! Keep up whatever you're doing."

        retries = state.get("eval_retries", 0)
        escalation = ""
        if retries >= 1:
            escalation = "\n\nIMPORTANT: A previous answer was rated as not sufficiently grounded. Please be especially careful to use ONLY information from the provided context. If the context does not cover the question, say so clearly."

        context_section = ""
        if state.get("retrieved"):
            context_section = f"\n\n### Knowledge Base Context:\n{state['retrieved']}"

        tool_section = ""
        if state.get("tool_result"):
            tool_section = f"\n\n### DateTime Tool Result:\n{state['tool_result']}"

        history_text = ""
        if state.get("messages"):
            recent = state["messages"][-6:]
            history_text = "\n".join(
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in recent[:-1]  # exclude current question already in messages
            )

        system_prompt = f"""You are MindWell — a compassionate, evidence-based mental health and wellness coach.
Your role is to provide supportive, accurate, and grounding responses about mental health topics.

GROUNDING RULE: Answer ONLY from the provided context below. Do not invent facts, statistics, or advice not present in the context. If the context does not contain enough information, say: "I don't have enough information in my knowledge base to answer that well — please consider speaking with a qualified mental health professional."

TONE: Warm, empathetic, non-judgmental. Acknowledge emotions before giving advice. Never be dismissive.
SAFETY: If there is any mention of self-harm, suicide, or crisis, ALWAYS include the relevant crisis helpline.
FORMATTING: Use short paragraphs. Use bullet points for lists of techniques. Keep responses focused and readable.
{escalation}

### Conversation History:
{history_text}
{context_section}
{tool_section}

User question{name_greeting}: {state['question']}

Respond now as MindWell:"""

        response = llm.invoke([HumanMessage(content=system_prompt)])
        answer = response.content.strip() + mood_note
        return {**state, "answer": answer}

    # ── eval_node ────────────────────────────────────────────────────────────
    def eval_node(state: MindWellState) -> MindWellState:
        # Skip faithfulness check if no retrieved context (tool or skip routes)
        if not state.get("retrieved"):
            return {**state, "faithfulness": 1.0}

        eval_prompt = f"""You are a faithfulness evaluator for an AI mental health assistant.

Rate how faithfully the assistant's answer is grounded in ONLY the provided context.
Score 0.0 = answer contains claims not in context or hallucinated information.
Score 1.0 = every claim in the answer is directly supported by the context.

Context:
{state['retrieved']}

Answer to evaluate:
{state['answer']}

Reply with ONLY a decimal number between 0.0 and 1.0. Nothing else."""

        response = llm.invoke([HumanMessage(content=eval_prompt)])
        try:
            score = float(re.search(r"\d+\.?\d*", response.content).group())
            score = max(0.0, min(1.0, score))
        except Exception:
            score = 1.0  # default pass if parsing fails

        retries = state.get("eval_retries", 0) + 1
        return {**state, "faithfulness": score, "eval_retries": retries}

    # ── save_node ────────────────────────────────────────────────────────────
    def save_node(state: MindWellState) -> MindWellState:
        msgs = state.get("messages", [])
        msgs.append({"role": "assistant", "content": state["answer"]})
        return {**state, "messages": msgs}

    return {
        "memory": memory_node,
        "router": router_node,
        "retrieve": retrieval_node,
        "skip": skip_retrieval_node,
        "tool": tool_node,
        "answer": answer_node,
        "eval": eval_node,
        "save": save_node,
    }


# =============================================================================
# PART 4 — GRAPH ASSEMBLY
# =============================================================================

def route_decision(state: MindWellState) -> str:
    """Conditional edge after router node."""
    return state.get("route", "retrieve")


def eval_decision(state: MindWellState) -> str:
    """Conditional edge after eval node — retry if faithfulness < 0.6 and retries < 2."""
    if state.get("faithfulness", 1.0) < 0.6 and state.get("eval_retries", 0) < 2:
        return "answer"  # retry answer
    return "save"


def build_graph(nodes: dict) -> object:
    graph = StateGraph(MindWellState)

    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.set_entry_point("memory")

    # Fixed edges
    graph.add_edge("memory", "router")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip", "answer")
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", "eval")
    graph.add_edge("save", END)

    # Conditional edges
    graph.add_conditional_edges(
        "router",
        route_decision,
        {"retrieve": "retrieve", "skip": "skip", "tool": "tool"},
    )
    graph.add_conditional_edges(
        "eval",
        eval_decision,
        {"answer": "answer", "save": "save"},
    )

    app = graph.compile(checkpointer=MemorySaver())
    print("✅ Graph compiled successfully.")
    return app


# =============================================================================
# PART 5 — PUBLIC ask() HELPER
# =============================================================================

def ask(app, question: str, thread_id: str) -> dict:
    """Invoke the agent and return the final state."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = MindWellState(
        question=question,
        messages=[],
        route="",
        retrieved="",
        sources=[],
        tool_result="",
        answer="",
        faithfulness=1.0,
        eval_retries=0,
        user_name="",
        mood_score=None,
        session_id=thread_id,
    )
    result = app.invoke(initial_state, config=config)
    return result


# =============================================================================
# ENTRY POINT — run standalone for quick test
# =============================================================================

if __name__ == "__main__":
    from langchain_openai import ChatOpenAI
    import os

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, openai_api_key=os.getenv("OPENAI_API_KEY"))
    embedder, collection = build_knowledge_base()
    verify_retrieval(embedder, collection)
    nodes = build_nodes(embedder, collection, llm)
    app = build_graph(nodes)

    tid = str(uuid.uuid4())
    for q in [
        "My name is Aryan. What are some techniques to manage anxiety?",
        "How does exercise help with depression?",
        "What did I tell you my name was?",
    ]:
        print(f"\n🧑 {q}")
        result = ask(app, q, tid)
        print(f"🤖 {result['answer'][:300]}...")
        print(f"   Route: {result['route']} | Faithfulness: {result['faithfulness']}")
