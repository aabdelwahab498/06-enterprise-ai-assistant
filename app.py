# -*- coding: utf-8 -*-
# مساعد مؤسسي: بيجاوب على أسئلة الموظفين عن سياسات الشركة وبياناتهم
# بيجمع 3 أفكار من المشاريع اللي فاتت:
#   - RAG على مستندات الشركة (زي المشروع الأول)
#   - أدوات function calling (زي المشروع التاني)
#   - حلقة agent (زي المشاريع 2 و5)
# والإضافة الجديدة: صلاحيات. الموظف العادي يشوف بياناته بس،
# والـ admin يقدر يسأل عن أي موظف.

import glob
import json
import os

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 3


# ---------- طبقة المعرفة (RAG على مستندات الشركة) ----------

def chunk_text(text, size=400, overlap=80):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut > start:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end - overlap > start else end
    return chunks


def embed_texts(texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs


class KnowledgeBase:
    """فهرس مستندات الشركة: بيتحمل مرة واحدة ويسترجع بالتشابه."""

    def __init__(self, folder="docs"):
        self.chunks = []
        for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
            with open(path, encoding="utf-8") as f:
                source = os.path.basename(path)
                for ch in chunk_text(f.read()):
                    self.chunks.append({"source": source, "text": ch})
        vecs = embed_texts([c["text"] for c in self.chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def search(self, query, k=TOP_K):
        q = embed_texts([query])
        _, ids = self.index.search(q, k)
        return [self.chunks[i] for i in ids[0]]


# ---------- الأدوات ----------

KB = None  # بيتملى في main


def search_policies(query):
    """أداة البحث في سياسات الشركة."""
    results = KB.search(query)
    return [{"source": c["source"], "text": c["text"]} for c in results]


def get_employee_info(email):
    """بيرجع بيانات موظف. الصلاحيات بتتفحص هنا، مش في الموديل."""
    with open("employees.json", encoding="utf-8") as f:
        employees = json.load(f)
    current = os.environ["CURRENT_USER_EMAIL"]
    me = employees[current]
    # موظف عادي يسأل عن نفسه بس
    if me["role"] != "admin" and email != current:
        return {"error": "مش مسموح ليك تشوف بيانات موظف تاني"}
    emp = employees.get(email)
    if not emp:
        return {"error": "الموظف ده مش موجود"}
    return {"email": email, **emp}


TOOLS = {
    "search_policies": search_policies,
    "get_employee_info": get_employee_info,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "name": "search_policies",
        "description": "يبحث في مستندات سياسات الشركة (الموارد البشرية، تقنية المعلومات) ويرجع الفقرات المناسبة.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "موضوع البحث بالعربي"},
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "get_employee_info",
        "description": "يرجع بيانات موظف: الاسم والقسم ورصيد الإجازات. الموظف العادي يشوف بياناته بس، والـ admin يشوف أي موظف.",
        "parameters": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "إيميل الموظف في الشركة"},
            },
            "required": ["email"],
        },
    },
]

SYSTEM = (
    "انت المساعد الداخلي لشركة النيل للتقنية. بترد باحترام وباختصار بالعربي. "
    "أسئلة السياسات جاوب عليها من أداة search_policies بس، واذكر اسم المستند اللي جبت منه. "
    "أسئلة بيانات الموظفين جاوب عليها من أداة get_employee_info بس. "
    "لو الأداة رجعت رفض صلاحية، انقل الرفض للموظف بشكل لطيف ومتحاولش تتعداه. "
    "لو سؤال مش عن الشركة، جاوب إن ده خارج شغلك."
)


def chat(messages):
    """حلقة الـ agent: نداء، تنفيذ أدوات، تكرار، لحد الرد النهائي."""
    while True:
        resp = client.responses.create(
            model=CHAT_MODEL,
            instructions=SYSTEM,
            input=messages,
            tools=TOOLS_SCHEMA,
        )
        messages.extend(resp.output)
        calls = [item for item in resp.output if item.type == "function_call"]
        if not calls:
            return resp.output_text
        for call in calls:
            args = json.loads(call.arguments)
            result = TOOLS[call.name](**args)
            print(f"  [الأداة: {call.name}({args})]")
            messages.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result, ensure_ascii=False),
            })


def main():
    global KB
    # نحدد الموظف الحالي من سطر الأوامر؛ الافتراضي أحمد (admin)
    import sys
    email = sys.argv[1] if len(sys.argv) > 1 else "ahmed@nile-tech.com"
    with open("employees.json", encoding="utf-8") as f:
        employees = json.load(f)
    if email not in employees:
        print(f"الإيميل {email} مش مسجل في الشركة.")
        return
    os.environ["CURRENT_USER_EMAIL"] = email
    me = employees[email]

    print("بيبني فهرس مستندات الشركة... (ثواني)")
    KB = KnowledgeBase()
    print(f"أهلاً {me['name']} ({me['dept']} - {me['role']}). اسأل عن السياسات أو بياناتك.")
    print("اكتب exit للخروج.\n")

    messages = []
    while True:
        try:
            q = input("انت: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        messages.append({"role": "user", "content": q})
        print(f"المساعد: {chat(messages)}\n")


if __name__ == "__main__":
    main()
