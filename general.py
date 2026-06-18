#!/usr/bin/env python3
import os, re, cv2, json, time, math, requests, threading
import numpy as np
from ultralytics import YOLO
from insightface.app import FaceAnalysis


OLLAMA_URL = "http://localhost:11434"

LLAMA_SUMMARY_MODEL = "llama3.2:1B"
LLAMA_FINAL_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"

YOLO_MODEL_PATH = "./yolo11n.pt"
CAMERA_INDEX = 0

KNOWN_FACE_DIR = "./known_faces"
EMBEDDING_JSON = "./embedding/office_embeddings.json"

TOP_K_RAG = 5
FACE_THRESHOLD = 0.45
YOLO_CONF = 0.35


EQUIPMENT_OBJECTS = [
    "laptop", "monitor", "keyboard", "mouse", "cell phone",
    "tv", "camera", "microphone", "speaker"
]

FURNITURE_OBJECTS = [
    "chair", "desk", "couch", "bench", "dining table"
]

WORK_OBJECTS = [
    "chair", "desk", "laptop", "monitor", "keyboard",
    "mouse", "cell phone", "book"
]


def has_phrase(q, phrase):
    return re.search(rf"\b{re.escape(phrase)}\b", q) is not None


def normalize_question(q):
    q = q.lower().strip()
    q = q.replace("keven", "kevin")
    q = q.replace("equipement", "equipment")
    q = q.replace("utility", "equipment")
    q = q.replace("utilities", "equipment")
    return q


def is_image_request(text):
    q = text.lower()
    return any(p in q for p in [
        "get image",
        "show image",
        "show picture",
        "get picture",
        "capture image",
        "camera image",
        "camera view",
        "get photo",
        "show photo",
        "display image",
        "display picture"
    ])


def ollama_generate(model, prompt, temperature=0.0, num_predict=140):
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict
            }
        },
        timeout=120
    )
    r.raise_for_status()
    return r.json()["response"].strip()


def ollama_embed(text):
    r = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60
    )
    r.raise_for_status()
    return np.array(r.json()["embedding"], dtype=np.float32)


def cosine_similarity(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def load_office_embeddings(path):
    if not os.path.exists(path):
        print(f"[WARN] embedding file not found: {path}")
        return []

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = []

    if isinstance(data, list):
        for item in data:
            text = item.get("text") or item.get("content") or item.get("chunk") or ""
            emb = item.get("embedding") or item.get("vector")
            if text and emb:
                docs.append({"text": text, "embedding": np.array(emb, dtype=np.float32)})

    elif isinstance(data, dict):
        for key, item in data.items():
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or item.get("chunk") or key
                emb = item.get("embedding") or item.get("vector")
                if text and emb:
                    docs.append({"text": text, "embedding": np.array(emb, dtype=np.float32)})

    print(f"[INFO] loaded RAG docs: {len(docs)}")
    return docs


def rag_search(query, docs, top_k=5):
    if not docs:
        return []

    q_emb = ollama_embed(query)
    scored = []

    for doc in docs:
        score = cosine_similarity(q_emb, doc["embedding"])
        scored.append((score, doc["text"]))

    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:top_k]


def load_known_faces(face_dir):
    known_faces = {}

    if not os.path.exists(face_dir):
        print(f"[WARN] known face dir not found: {face_dir}")
        return known_faces

    for file in os.listdir(face_dir):
        if file.endswith(".npy"):
            name = file[:-4].lower()
            emb = np.load(os.path.join(face_dir, file))
            emb = emb / np.linalg.norm(emb)
            known_faces[name] = emb.astype(np.float32)

    print(f"[INFO] loaded known faces: {list(known_faces.keys())}")
    return known_faces


def init_face_model():
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=-1)
    return app


def detect_and_recognize_faces(frame, face_app, known_faces):
    faces = face_app.get(frame)
    results = []

    for face in faces:
        current = face.embedding
        current = current / np.linalg.norm(current)

        best_name = "unknown"
        best_score = -1.0

        for name, known_emb in known_faces.items():
            score = float(np.dot(current, known_emb))
            if score > best_score:
                best_score = score
                best_name = name

        if best_score < FACE_THRESHOLD:
            best_name = "unknown"

        x1, y1, x2, y2 = face.bbox.astype(int)

        results.append({
            "name": best_name,
            "similarity": round(best_score, 3),
            "box": [int(x1), int(y1), int(x2), int(y2)]
        })

    return results


class SensorCamera:
    def __init__(self, camera_index, yolo_model_path, known_faces):
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index: {camera_index}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.yolo = YOLO(yolo_model_path)
        self.yolo.to("cpu")

        self.known_faces = known_faces
        self.face_app = init_face_model()

        self.running = True
        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_facts = {
            "timestamp": "",
            "objects": [],
            "faces": [],
            "relations": []
        }

        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def read_fresh_frame(self):
        frame = None

        for _ in range(5):
            ret, temp = self.cap.read()
            if ret and temp is not None and temp.size > 0:
                frame = temp.copy()
            time.sleep(0.03)

        return frame

    def loop(self):
        while self.running:
            frame = self.read_fresh_frame()

            if frame is None:
                time.sleep(0.2)
                continue

            try:
                facts = self.extract_facts(frame)

                with self.lock:
                    self.latest_facts = facts
                    self.latest_frame = frame.copy()

            except Exception as e:
                print(f"[WARN] sensor error: {e}")

            time.sleep(0.5)

    def extract_facts(self, frame):
        facts = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "objects": [],
            "faces": [],
            "relations": []
        }

        results = self.yolo(frame, verbose=False, device="cpu")
        objects = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if conf < YOLO_CONF:
                    continue

                name = self.yolo.names[cls_id].lower()
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                objects.append({
                    "name": name,
                    "confidence": round(conf, 2),
                    "box": [round(x1), round(y1), round(x2), round(y2)]
                })

        facts["objects"] = objects
        facts["faces"] = detect_and_recognize_faces(frame, self.face_app, self.known_faces)
        facts["relations"] = build_relations(objects)

        return facts

    def get_facts(self):
        with self.lock:
            return json.loads(json.dumps(self.latest_facts))

    def annotate_frame(self, frame, facts):
        out = frame.copy()

        for obj in facts["objects"]:
            x1, y1, x2, y2 = obj["box"]
            label = f'{obj["name"]} {obj["confidence"]:.2f}'

            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                out,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        for face in facts["faces"]:
            x1, y1, x2, y2 = face["box"]
            label = f'{face["name"]} {face["similarity"]:.2f}'

            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                out,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

        return out

    def show_current_image(self):
        frame = self.read_fresh_frame()

        if frame is None:
            with self.lock:
                if self.latest_frame is None:
                    return False
                frame = self.latest_frame.copy()

        facts = self.extract_facts(frame)

        with self.lock:
            self.latest_frame = frame.copy()
            self.latest_facts = facts

        display = self.annotate_frame(frame, facts)

        cv2.namedWindow("Current Camera Image", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Current Camera Image", 900, 650)
        cv2.imshow("Current Camera Image", display)

        # Important: waitKey must be called repeatedly so Ubuntu window actually paints.
        for _ in range(30):
            cv2.waitKey(30)

        return True

    def stop(self):
        self.running = False
        self.cap.release()
        cv2.destroyAllWindows()


def build_relations(objects):
    relations = []

    for i, a in enumerate(objects):
        for j, b in enumerate(objects):
            if i == j:
                continue

            relations.append({
                "subject": a["name"],
                "relation": spatial_relation(a, b),
                "object": b["name"]
            })

    return relations


def spatial_relation(a, b):
    ax1, ay1, ax2, ay2 = a["box"]
    bx1, by1, bx2, by2 = b["box"]

    acx = (ax1 + ax2) / 2
    bcx = (bx1 + bx2) / 2
    acy = (ay1 + ay2) / 2
    bcy = (by1 + by2) / 2

    dist = math.sqrt((acx - bcx) ** 2 + (acy - bcy) ** 2)

    if dist < 120:
        return "near"
    if acx < bcx:
        return "left_of"
    if acx > bcx:
        return "right_of"

    return "unknown"


def apply_ontology(sensor_facts):
    object_names = [o["name"] for o in sensor_facts["objects"]]
    faces = [f["name"] for f in sensor_facts["faces"] if f["name"] != "unknown"]

    typed_objects = []

    for name in object_names:
        if name in FURNITURE_OBJECTS:
            obj_type = "furniture"
        elif name in EQUIPMENT_OBJECTS:
            obj_type = "equipment"
        elif name == "person":
            obj_type = "human"
        elif name == "book":
            obj_type = "document"
        else:
            obj_type = "unknown"

        typed_objects.append({
            "object": name,
            "type": obj_type
        })

    furniture = sorted(set(o for o in object_names if o in FURNITURE_OBJECTS))
    equipment = sorted(set(o for o in object_names if o in EQUIPMENT_OBJECTS))
    work_objects = sorted(set(o for o in object_names if o in WORK_OBJECTS))

    has_person = "person" in object_names or len(faces) > 0
    is_occupied = has_person
    is_working = has_person and len(work_objects) > 0
    is_typing = has_person and "keyboard" in object_names

    meanings = []

    if has_person:
        meanings.append("A person is visually detected.")
    else:
        meanings.append("No person is visually detected.")

    if faces:
        meanings.append("Recognized faces: " + ", ".join(faces) + ".")

    if is_occupied:
        if faces:
            meanings.append(f"The office is occupied by {faces[0]}.")
        else:
            meanings.append("The office is occupied.")

    if furniture:
        meanings.append("Furniture detected: " + ", ".join(furniture) + ".")

    if equipment:
        meanings.append("Equipment detected: " + ", ".join(equipment) + ".")

    if is_typing:
        if faces:
            meanings.append(f"{faces[0]} may be typing because a keyboard is detected.")
        else:
            meanings.append("The person may be typing because a keyboard is detected.")
    elif is_working:
        if faces:
            meanings.append(f"{faces[0]} is probably working based on office ontology.")
        else:
            meanings.append("The detected person is probably working based on office ontology.")

    return {
        "typed_objects": typed_objects,
        "recognized_faces": faces,
        "furniture": furniture,
        "equipment": equipment,
        "work_objects": work_objects,
        "is_occupied": is_occupied,
        "is_working": is_working,
        "is_typing": is_typing,
        "meanings": meanings
    }


def count_object(name, object_names):
    return sum(1 for o in object_names if o == name)


def detected_object_answer(q, object_names):
    known_query_objects = sorted(set(
        FURNITURE_OBJECTS
        + EQUIPMENT_OBJECTS
        + WORK_OBJECTS
        + ["person", "book", "cup", "bottle", "board"]
    ))

    for obj in known_query_objects:
        if has_phrase(q, obj):
            c = count_object(obj, object_names)

            if c > 0:
                if c == 1:
                    return f"{obj.capitalize()} is detected."
                return f"{c} {obj}s are detected."

            return f"{obj.capitalize()} is not detected."

    return None


def direct_sensor_answer(user_input, sensor_facts, ontology_result):
    if is_image_request(user_input):
        return "__SHOW_IMAGE__"

    q = normalize_question(user_input)

    object_names = [o["name"] for o in sensor_facts["objects"]]
    faces = [f["name"] for f in sensor_facts["faces"] if f["name"] != "unknown"]

    unique_objects = sorted(set(object_names))
    unique_faces = sorted(set(faces))

    furniture = ontology_result["furniture"]
    equipment = ontology_result["equipment"]

    if has_phrase(q, "occupied") or has_phrase(q, "occupy"):
        if unique_faces:
            return f"The office is occupied by {unique_faces[0].capitalize()}."
        if "person" in unique_objects:
            return "The office is occupied."
        return "The office is not occupied."

    if has_phrase(q, "kevin") and (has_phrase(q, "typing") or has_phrase(q, "keyboard") or has_phrase(q, "type")):
        if "kevin" not in unique_faces:
            return "Kevin is not detected."
        if "keyboard" in unique_objects:
            return "Kevin may be typing with the keyboard."
        return "Kevin is detected, but keyboard is not detected."

    if (
        has_phrase(q, "what does he do")
        or has_phrase(q, "what is he doing")
        or has_phrase(q, "what's he doing")
    ):
        if not unique_faces:
            return "No recognized person is detected."

        person = unique_faces[0].capitalize()

        if ontology_result["is_typing"]:
            return f"{person} may be typing with the keyboard."
        if ontology_result["is_working"]:
            return f"{person} is working."
        return f"{person} is detected, but activity is unknown."

    if has_phrase(q, "kevin") and any(has_phrase(q, w) for w in ["do", "doing", "work", "working", "activity"]):
        if "kevin" not in unique_faces:
            return "Kevin is not detected."
        if ontology_result["is_typing"]:
            return "Kevin may be typing with the keyboard."
        if ontology_result["is_working"]:
            return "Kevin is working."
        return "Kevin is detected, but activity is unknown."

    if has_phrase(q, "kevin"):
        if "kevin" in unique_faces:
            return "Kevin is detected."
        return "Kevin is not detected."

    if any(has_phrase(q, w) for w in ["person", "people", "human"]):
        if unique_faces:
            names = ", ".join(name.capitalize() for name in unique_faces)
            return f"Detected person: {names}."
        if "person" in unique_objects:
            return "A person is detected."
        return "No person is detected."

    if has_phrase(q, "furniture") or has_phrase(q, "chair") or has_phrase(q, "desk"):
        asked_parts = [obj for obj in FURNITURE_OBJECTS if has_phrase(q, obj)]

        if asked_parts:
            results = []
            for obj in asked_parts:
                c = count_object(obj, object_names)
                results.append(f"{obj}: {'detected' if c > 0 else 'not detected'}")
            return ", ".join(results) + "."

        if furniture:
            return "Detected furniture: " + ", ".join(furniture) + "."
        return "No furniture is detected."

    if any(has_phrase(q, w) for w in ["equipment", "device", "devices"]):
        asked_equipment = [obj for obj in EQUIPMENT_OBJECTS if has_phrase(q, obj)]

        if asked_equipment:
            results = []
            for obj in asked_equipment:
                c = count_object(obj, object_names)
                results.append(f"{obj}: {'detected' if c > 0 else 'not detected'}")
            return ", ".join(results) + "."

        if equipment:
            return "Detected equipment: " + ", ".join(equipment) + "."
        return "No equipment is detected."

    obj_answer = detected_object_answer(q, object_names)
    if obj_answer:
        return obj_answer

    if (
        has_phrase(q, "what do you see")
        or has_phrase(q, "what are things")
        or has_phrase(q, "objects")
    ):
        if unique_objects:
            return "Detected objects: " + ", ".join(unique_objects) + "."
        return "No objects are detected."

    if has_phrase(q, "working") or has_phrase(q, "work"):
        if ontology_result["is_typing"]:
            if unique_faces:
                return f"{unique_faces[0].capitalize()} may be typing with the keyboard."
            return "The detected person may be typing with the keyboard."
        if ontology_result["is_working"]:
            if unique_faces:
                return f"{unique_faces[0].capitalize()} is working."
            return "The detected person is working."
        return "Working activity is not detected."

    return None


def summarize_input(user_input, sensor_facts):
    prompt = f"""
You are llama3.2:1B.

Task:
Summarize the user's console input and current sensor facts for RAG search.
Do not answer the user.

User input:
{user_input}

Sensor facts:
{json.dumps(sensor_facts, indent=2, ensure_ascii=False)}

Return:
summary: ...
intent: ...
sensor_objects: ...
sensor_faces: ...
keywords: ...
"""

    return ollama_generate(
        LLAMA_SUMMARY_MODEL,
        prompt,
        temperature=0.0,
        num_predict=140
    )


def build_rag_context(rag_results):
    if not rag_results:
        return "No previous RAG context found."

    text = ""
    for score, chunk in rag_results:
        text += f"- score={score:.3f}: {chunk}\n"

    return text


def build_final_prompt(user_input, summary, rag_context, sensor_facts, ontology_result):
    return f"""
You are llama3.2:3b.
You are the final office context assistant.

Rules:
- Answer only from Current sensor facts and Ontology result.
- Do not use general office knowledge.
- Do not invent visible objects.
- Do not mention objects unless they are in Current sensor facts.objects.
- RAG is background only, not visual evidence.
- Never claim object count unless it appears in sensor facts.
- If activity is asked, use ontology_result.is_working or ontology_result.is_typing.
- If occupancy is asked, use ontology_result.is_occupied.
- Keep answer short.
- Do not repeat the question.
- Do not ask another question.

Original user input:
{user_input}

Summary from llama3.2:1B:
{summary}

RAG context:
{rag_context}

Current sensor facts:
{json.dumps(sensor_facts, indent=2, ensure_ascii=False)}

Ontology result:
{json.dumps(ontology_result, indent=2, ensure_ascii=False)}

Final answer only:
"""


def generate_final_answer(user_input, summary, rag_context, sensor_facts, ontology_result):
    return ollama_generate(
        LLAMA_FINAL_MODEL,
        build_final_prompt(
            user_input,
            summary,
            rag_context,
            sensor_facts,
            ontology_result
        ),
        temperature=0.0,
        num_predict=100
    )


def main():
    print("General Office Sensor-sLLM Started")
    print("camera sensor -> YOLOv11 CPU + InsightFace CPU")
    print("console + sensor -> llama3.2:1B summary")
    print("summary -> nomic-embed-text RAG")
    print("direct sensor guard -> object/person/activity/image/occupied")
    print("image request -> fresh cv2.imshow annotated frame, no saving")
    print("Type 'exit' or 'quit' to stop.\n")

    rag_docs = load_office_embeddings(EMBEDDING_JSON)
    known_faces = load_known_faces(KNOWN_FACE_DIR)

    camera = SensorCamera(CAMERA_INDEX, YOLO_MODEL_PATH, known_faces)

    try:
        while True:
            user_input = input("You: ").strip()

            if user_input.lower() in ["exit", "quit"]:
                break

            if not user_input:
                continue

            sensor_facts = camera.get_facts()
            ontology_result = apply_ontology(sensor_facts)

            direct = direct_sensor_answer(user_input, sensor_facts, ontology_result)

            if direct == "__SHOW_IMAGE__":
                ok = camera.show_current_image()
                answer = "Current camera image is displayed." if ok else "No camera image is available."

            elif direct:
                answer = direct

            else:
                summary = summarize_input(user_input, sensor_facts)
                rag_results = rag_search(summary, rag_docs, top_k=TOP_K_RAG)
                rag_context = build_rag_context(rag_results)

                answer = generate_final_answer(
                    user_input=user_input,
                    summary=summary,
                    rag_context=rag_context,
                    sensor_facts=sensor_facts,
                    ontology_result=ontology_result
                )

            print(f"Assistant: {answer}\n")

    finally:
        camera.stop()
        print("Stopped.")


if __name__ == "__main__":
    main()
