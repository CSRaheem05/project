// index.js
import "dotenv/config";
import express from "express";
import cors from "cors";
import multer from "multer";
import path from "path";
import fs from "fs";

import { GoogleGenerativeAI } from "@google/generative-ai";
import vision from "@google-cloud/vision";
import speech from "@google-cloud/speech";
import admin from "firebase-admin";

const app = express();

/* =========================
   إعدادات عامة
========================= */
app.use(cors());
app.use(express.json({ limit: "5mb" }));
app.use(express.urlencoded({ extended: true }));
app.use(express.static("public"));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 20 * 1024 * 1024 }, // 20MB
});

// ملف مفتاح GCP (Vision & Speech)
const KEY_FILE = process.env.GOOGLE_APPLICATION_CREDENTIALS;
console.log("🔑 KEY_FILE from .env:", KEY_FILE);
console.log("📂 Exists?", fs.existsSync(KEY_FILE));

/* =========================
   Firebase Admin (Firestore)
========================= */
const serviceAccount = JSON.parse(
  fs.readFileSync("./firebase-service-account.json", "utf8")
);

admin.initializeApp({
  credential: admin.credential.cert(serviceAccount),
});

const db = admin.firestore();

/* =========================
   Gemini (تصنيف الخبر)
========================= */
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const classifyModel = genAI.getGenerativeModel({
  model: "gemini-2.0-flash", // ✅ الأحدث
  generationConfig: { responseMimeType: "application/json", temperature: 0.2 },
});

function buildPrompt(text) {
  return `المهمة: صنّف الخبر إلى واحدة فقط من {صحيح, مشكوك فيه, كاذب}.
أعد JSON فقط بدون أي نص إضافي وبالمفاتيح التالية:
- "label": إحدى القيم { "صحيح", "مشكوك فيه", "كاذب" }
- "confidence_pct": رقم صحيح من 0 إلى 100
- "explanation": سطر واحد يوضح السبب بإيجاز
- "evidence_urls": مصفوفة عناوين URL (ضع روابط موثوقة إذا أمكن، وإذا ما في اتركها فارغة)
النص:
"""${text}"""`;
}

function safeParseJSON(raw) {
  try {
    return JSON.parse(raw);
  } catch {
    const fenced = raw.match(/```json\s*([\s\S]*?)\s*```/i);
    if (fenced) {
      try {
        return JSON.parse(fenced[1]);
      } catch {}
    }
    const brace = raw.match(/\{[\s\S]*\}/);
    if (brace) {
      try {
        return JSON.parse(brace[0]);
      } catch {}
    }
    return null;
  }
}

function normalize(resp) {
  let { label, confidence_pct, confidence, explanation, evidence_urls } =
    resp || {};
  if (confidence_pct == null && confidence != null) {
    const x = parseFloat(confidence);
    confidence_pct = isNaN(x)
      ? 50
      : Math.round(Math.min(1, Math.max(0, x)) * 100);
  }
  if (confidence_pct == null) confidence_pct = 50;
  if (!["صحيح", "مشكوك فيه", "كاذب"].includes(label)) label = "مشكوك فيه";
  if (!Array.isArray(evidence_urls)) evidence_urls = [];
  return {
    label,
    confidence: +(confidence_pct / 100).toFixed(2),
    confidence_pct,
    explanation: explanation || "",
    evidence_urls,
  };
}

/* =========================
   API: Classify نص
========================= */
app.post("/api/classify", async (req, res) => {
  try {
    const { text, userId } = req.body;
    if (!text || !text.trim())
      return res.status(400).json({ error: "النص مطلوب" });
    if (!userId) return res.status(400).json({ error: "userId مطلوب" });

    const result = await classifyModel.generateContent(buildPrompt(text));
    const raw = result.response.text();
    console.log("RAW GEMINI RESPONSE:", raw); // Debug
    const parsed = safeParseJSON(raw);

    if (!parsed)
      return res.status(500).json({ error: "تعذر قراءة استجابة التصنيف." });

    const normalized = normalize(parsed);

    // ✨ حفظ في Firestore
    await db
      .collection("newsHistory")
      .doc(userId)
      .collection("items")
      .add({
        text,
        ...normalized,
        ts: admin.firestore.FieldValue.serverTimestamp(),
      });

    return res.json(normalized);
  } catch (e) {
    console.error("CLASSIFY_ERR:", e);
    return res.status(500).json({ error: e.message });
  }
});

/* =========================
   API: Classify صورة (OCR + Gemini)
========================= */
app.post("/api/classify-image", upload.single("image"), async (req, res) => {
  try {
    const { userId } = req.body;
    if (!req.file)
      return res.status(400).json({ error: "يرجى إرفاق صورة بالحقل 'image'" });
    if (!userId) return res.status(400).json({ error: "userId مطلوب" });

    // 🟢 OCR باستخدام Vision
    const visionClient = new vision.ImageAnnotatorClient({
      keyFilename: KEY_FILE
    });

    let fullText = "";
    const [docResult] = await visionClient.documentTextDetection({
      image: { content: req.file.buffer },
    });
    if (docResult?.fullTextAnnotation?.text) {
      fullText = docResult.fullTextAnnotation.text;
    }
    if (!fullText) {
      const [simpleResult] = await visionClient.textDetection({
        image: { content: req.file.buffer },
      });
      if (simpleResult?.textAnnotations?.length) {
        fullText = simpleResult.textAnnotations[0].description || "";
      }
    }
    fullText = (fullText || "").trim();

    if (!fullText) {
      return res.json({
        text: "",
        message: "⚠️ لم يتم العثور على نص مقروء في الصورة.",
      });
    }

    // 🟢 تصنيف النص باستخدام Gemini
    const result = await classifyModel.generateContent(buildPrompt(fullText));
    const raw = result.response.text();
    console.log("RAW GEMINI RESPONSE (IMAGE):", raw);
    const parsed = safeParseJSON(raw);

    if (!parsed)
      return res.status(500).json({ error: "تعذر قراءة استجابة التصنيف." });

    const normalized = normalize(parsed);

    // 🟢 حفظ في Firestore
    await db
      .collection("newsHistory")
      .doc(userId)
      .collection("items")
      .add({
        text: fullText,
        ...normalized,
        ts: admin.firestore.FieldValue.serverTimestamp(),
      });

    return res.json({ text: fullText, ...normalized });
  } catch (e) {
    console.error("CLASSIFY_IMG_ERR:", e);
    return res.status(500).json({ error: e.message });
  }
});

/* =========================
   API: Get History
========================= */
app.get("/api/history/:userId", async (req, res) => {
  try {
    const { userId } = req.params;
    if (!userId) return res.status(400).json({ error: "userId مطلوب" });

    const snap = await db
      .collection("newsHistory")
      .doc(userId)
      .collection("items")
      .orderBy("ts", "desc")
      .limit(50)
      .get();

    const items = snap.docs.map((doc) => ({ id: doc.id, ...doc.data() }));
    res.json(items);
  } catch (e) {
    console.error("HISTORY_ERR:", e);
    res.status(500).json({ error: e.message });
  }
});

/* =========================
   API: Delete History
========================= */
app.delete("/api/history/:userId", async (req, res) => {
  try {
    const { userId } = req.params;
    const colRef = db
      .collection("newsHistory")
      .doc(userId)
      .collection("items");

    const snap = await colRef.get();
    const batch = db.batch();
    snap.forEach((doc) => batch.delete(doc.ref));
    await batch.commit();

    res.json({ ok: true, message: "تم مسح السجل" });
  } catch (e) {
    console.error("DEL_HISTORY_ERR:", e);
    res.status(500).json({ error: e.message });
  }
});

/* =========================
   صفحات الواجهة
========================= */
app.get("/", (_, res) => res.redirect("/login"));

app.get("/login", (_, res) =>
  res.sendFile(path.resolve(process.cwd(), "public/login.html"))
);

app.get("/index", (_, res) =>
  res.sendFile(path.resolve(process.cwd(), "public/index.html"))
);

app.get("/history", (_, res) =>
  res.sendFile(path.resolve(process.cwd(), "public/history.html"))
);

/* =========================
   تشغيل السيرفر
========================= */
function start(port, triesLeft = 5) {
  const server = app
    .listen(port, () =>
      console.log(`تحقّق يعمل على http://localhost:${port}`)
    )
    .on("error", (err) => {
      if (err.code === "EADDRINUSE" && triesLeft > 0) {
        const next = port + 1;
        console.warn(`البورت ${port} محجوز.. المحاولة على ${next}`);
        start(next, triesLeft - 1);
      } else {
        console.error("SERVER_ERR:", err);
        process.exit(1);
      }
    });
}

start(parseInt(process.env.PORT || "3000", 10));
