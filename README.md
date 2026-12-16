# 🌌 Vocab Universe · เครือข่ายรากศัพท์ Oxford 3000 + IPA

เว็บแอปพลิเคชันแสดงผลและวิเคราะห์คำศัพท์ภาษาอังกฤษแบบ **Interactive 4 ชั้น** เชื่อมโยงข้อมูลจากสคริปต์ Python เข้าสู่กราฟลูกแก้วเรืองแสงบน HTML5 Canvas รองรับคำศัพท์ระดับ 3,000+ คำ และ 150 รากศัพท์

🔗 **Live Demo:** `https://phxrxwxdxx.github.io/vocab-universe/`

---

## ✨ ฟีเจอร์หลัก

* **ชั้นที่ 1 — เครือข่ายรากศัพท์ (Network Graph):** แสดงกลุ่มรากศัพท์พร้อมวงแหวนสัดส่วนระดับความยาก CEFR (A1–B2) และจัดอันดับรากศัพท์คำยาก (B2)
* **ชั้นที่ 2 — วงโคจร 4 ระดับ (Radial Orbit):** ซูมดูคำศัพท์ในรากที่เลือกเรียงตามระดับความยาก A1 → B2 พร้อมสัญลักษณ์การออกเสียง **IPA (UK/US)**
* **ชั้นที่ 3 — ใยคำพ้องและสายประโยค (Synonym Web & Sentence Chain):** แสดงคำพ้องความหมายพร้อมป้ายความต่างของน้ำหนักคำ (**Nuance**) สายลูกแก้วประโยคตัวอย่าง และปุ่มฟังเสียงอ่าน (1.0x / 0.7x)
* **ชั้นที่ 4 — เจาะลึกคำพ้องและโหมดฝึกจำ:** ดับเบิลคลิกที่คำพ้องเพื่อเจาะลึกต่อเนื่องไม่รู้จบ พร้อมปุ่ม **🎯 ฝึกคำพ้อง** สำหรับทายคำศัพท์จาก IPA
* **โหมดมืด / โหมดสว่าง (Dark & Light Mode):** ปรับสีทั้ง UI และ Canvas อัตโนมัติ พร้อมช่องค้นหาแบบ Real-time

---

## 🛠️ Tech Stack

* **Data Pipeline:** Python, Pandas, Requests, Free Dictionary API, Datamuse API, `deep-translator`, `eng-to-ipa`, `wordfreq`
* **Frontend:** Vanilla HTML5, CSS3 (CSS Variables), JavaScript (ES6+), HTML5 Canvas 2D, Web Speech API

---

## 📁 โครงสร้างโปรเจกต์

```text
vocab-universe/
├── index.html                  # หน้าเว็บหลัก (โหลด data/vocab_graph.json อัตโนมัติ)
├── data/
│   └── vocab_graph.json        # ไฟล์ข้อมูลที่สร้างจากสคริปต์ Python
├── scripts/
│   ├── build_vocab_universe.py # สคริปต์ดึง IPA, คำแปล, รากศัพท์ และคำพ้อง
│   └── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 วิธีรันบนเครื่อง

### 1. สร้างข้อมูลคำศัพท์ด้วย Python
```bash
cd scripts
pip install -r requirements.txt
python build_vocab_universe.py --limit 0 --output ../data/vocab_graph.json
```

### 2. เปิดหน้าเว็บผ่าน Local Server
> ต้องเปิดผ่าน Local Server เพื่อให้เบราว์เซอร์โหลดไฟล์ `data/vocab_graph.json` ได้
```bash
python -m http.server 8000
```
จากนั้นเปิดเบราว์เซอร์ไปที่ `http://localhost:8000`