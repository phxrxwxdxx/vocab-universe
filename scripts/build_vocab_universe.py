import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from tqdm import tqdm

try:
    from deep_translator import GoogleTranslator
except ImportError:
    GoogleTranslator = None

try:
    import eng_to_ipa as ipa_fallback
except ImportError:
    ipa_fallback = None

try:
    from wordfreq import top_n_list, zipf_frequency
except ImportError:
    top_n_list = None
    zipf_frequency = None


# ======================================================================
# 1. แหล่งดาวน์โหลดชุดคำศัพท์ Oxford 3000 อัตโนมัติ (เมื่อยังไม่มีไฟล์ CSV)
# ======================================================================
OXFORD_3000_URLS = [
    # แหล่ง Open-source Oxford 3000 / 5000 จริงบน GitHub
    "https://raw.githubusercontent.com/nalgeon/words/main/data/oxford-5k.csv",
    "https://raw.githubusercontent.com/sapbmw/The-Oxford-3000/master/The_Oxford_3000.txt",
    "https://raw.githubusercontent.com/ciwga/Oxford3000_Vocab/main/oxford3000_vocabulary_with_collocations_and_definitions_datasets.csv",
]

# ชุดคำศัพท์ตั้งต้น (ใช้กรณีออฟไลน์หรือยังไม่มีไฟล์ CSV)
FALLBACK_STARTER_WORDS = [
    ("station", "n.", "A1"), ("understand", "v.", "A1"), ("stand", "v.", "A1"),
    ("stay", "v.", "A1"), ("assistant", "n.", "A2"), ("state", "n.", "A2"),
    ("establish", "v.", "B1"), ("distance", "n.", "A2"), ("consistent", "adj.", "B2"),
    ("institution", "n.", "B2"), ("constitute", "v.", "B2"), ("stable", "adj.", "B2"),
    ("position", "n.", "A2"), ("positive", "adj.", "A2"), ("opposite", "adj.", "A1"),
    ("purpose", "n.", "A2"), ("suppose", "v.", "A2"), ("propose", "v.", "B2"),
    ("expose", "v.", "B2"), ("compose", "v.", "B2"), ("deposit", "n.", "B2"),
    ("component", "n.", "B2"), ("famous", "adj.", "A1"), ("dangerous", "adj.", "A1"),
    ("delicious", "adj.", "A1"), ("nervous", "adj.", "A2"), ("serious", "adj.", "A2"),
    ("curious", "adj.", "B1"), ("obvious", "adj.", "B1"), ("ambitious", "adj.", "B1"),
    ("continuous", "adj.", "B2"), ("conscious", "adj.", "B2"), ("enormous", "adj.", "A2"),
    ("transport", "n.", "A2"), ("important", "adj.", "A1"), ("report", "n.", "A1"),
    ("support", "v.", "A2"), ("export", "v.", "B1"), ("import", "v.", "B1"),
    ("portable", "adj.", "B2"), ("opportunity", "n.", "A2"), ("produce", "v.", "A2"),
    ("introduce", "v.", "A1"), ("reduce", "v.", "A2"), ("education", "n.", "A2"),
    ("conduct", "v.", "B2"), ("product", "n.", "A1"), ("respect", "n.", "B1"),
    ("expect", "v.", "A2"), ("inspect", "v.", "B2"), ("perspective", "n.", "B2"),
    ("aspect", "n.", "B2"), ("suspect", "v.", "B2"), ("describe", "v.", "A1"),
    ("script", "n.", "B1"), ("subscribe", "v.", "B2"), ("prescribe", "v.", "B2"),
    ("vision", "n.", "B2"), ("visit", "v.", "A1"), ("television", "n.", "A1"),
    ("provide", "v.", "A2"), ("evidence", "n.", "B1"), ("review", "n.", "A2"),
    ("predict", "v.", "A2"), ("dictionary", "n.", "A1"), ("indicate", "v.", "B1"),
    ("contradict", "v.", "B2"), ("prefer", "v.", "A1"), ("different", "adj.", "A1"),
    ("offer", "v.", "A2"), ("refer", "v.", "A2"), ("transfer", "v.", "B2"),
    ("suffer", "v.", "B1"), ("conference", "n.", "A2"), ("admit", "v.", "B1"),
    ("commit", "v.", "B1"), ("permit", "v.", "B2"), ("submit", "v.", "B2"),
    ("mission", "n.", "B2"), ("dismiss", "v.", "B2"), ("accept", "v.", "A2"),
    ("receive", "v.", "A2"), ("concept", "n.", "B2"), ("perceive", "v.", "B2"),
    ("capable", "adj.", "B2"), ("capture", "v.", "B2"), ("structure", "n.", "A2"),
    ("construct", "v.", "B2"), ("instruct", "v.", "B2"), ("destroy", "v.", "A2"),
    ("industry", "n.", "A2"), ("instrument", "n.", "A2"), ("attract", "v.", "B1"),
    ("contract", "n.", "B2"), ("extract", "v.", "B2"), ("distract", "v.", "B2"),
    ("progress", "n.", "A2"), ("graduate", "v.", "B1"), ("aggressive", "adj.", "B2"),
    ("transform", "v.", "B2"), ("inform", "v.", "B1"), ("perform", "v.", "A2"),
    ("uniform", "n.", "A2"), ("reform", "n.", "B2"),
]


# ======================================================================
# 2. พจนานุกรม 150 รากศัพท์และหน่วยคำ (130 รากหลัก + 20 Prefix/Suffix)
# รูปแบบ tuple: (id, label, meaning_th, type, include_regex, exclude_regex)
# ======================================================================
ROOT_RULES: List[Tuple[str, str, str, str, str, Optional[str]]] = [
    # --- 130 Core Latin & Greek Roots ---
    ("sta", "sta / sist / stit", "ยืน, ตั้งอยู่", "root", r"(stat|sist|stit|stand|stay|stabl|estab|distanc|substanc|circumstanc|obstacl|instan)", r"^(taste|waste|fast|last|past|cast|vast)"),
    ("pos", "pos / pon", "วาง, ตำแหน่ง", "root", r"(posit|pos[ea]|pos[iu]|pon[ae]|ponen|pound|purpos|suppos|oppos|compos|expos|propos|dispos|impos|depos)", r"^(pony|pond|spoon|sponge)"),
    ("duc", "duc / duct", "นำทาง, ชักนำ", "root", r"(duc[et]|duct|educat|introduc|produc|reduc|seduc|induc|deduc)", r"^(duck)"),
    ("fac", "fac / fact / fect / fic", "ทำ, สร้าง", "root", r"(fact|fect|fic[aei]|facil|facult|manufact|satisf|benef|offic|artific|signific|magnific|sacrific|suffic|defic|effic|profic)", r"^(face|surface|office_none)"),
    ("spect", "spect / spic", "มอง, ดู", "root", r"(spect|spic|suspici|despis|respit)", None),
    ("port", "port", "ขนส่ง, พกพา, ท่าเรือ", "root", r"(port|opportun)", r"^(sport|short|sort)"),
    ("scrib", "scrib / script", "เขียน, บันทึก", "root", r"(scrib|script)", None),
    ("vis", "vid / vis / view", "เห็น, ภาพ", "root", r"(vis[aeiou]|vid[aei]|view|survey|advic|advis|envy|eviden|provid|divid_no)", r"^(divid|individ|vivid_no)"),
    ("dict", "dic / dict", "พูด, กล่าว, ชี้", "root", r"(dict|dicat|indic|dedic|predic|verdic|addic)", r"^(medic)"),
    ("fer", "fer / lat", "นำมา, แบก, ส่งต่อ", "root", r"(fer[aeir]|ferr|refer|prefer|differ|offer|suffer|transfer|confer|infer|interfer|relat|translat|legislat)", r"^(ferry_no|fertile_no|late$|later|latest|plate|flat|slate)"),
    ("mit", "mit / miss", "ส่ง, ปล่อย", "root", r"(mit$|mitt|miss[aeiou]|admit|commit|permit|submit|omit|emit|transmit|dismiss|promis|compromis)", r"^(mitten|smith|limit_no|summit_no)"),
    ("press", "press", "กด, ดัน, แสดงออก", "root", r"(press)", None),
    ("tract", "tract", "ดึง, ลาก", "root", r"(tract|treat|retreat|portray)", None),
    ("vert", "vert / vers", "หมุน, เปลี่ยนทิศ", "root", r"(vert|vers[aeio]|divorc)", r"^(overt_no|every|never|ever|very|silver|river|fever|cover|hover|lover)"),
    ("form", "form", "รูปร่าง, ก่อร่าง", "root", r"(form)", None),
    ("struct", "struct / stru", "สร้าง, โครงสร้าง", "root", r"(struct|stru[ce]|destroy|industr|instrum)", None),
    ("cept", "cap / cept / ceiv / cip", "จับ, รับ", "root", r"(cept|ceiv|cip[aei]|capt|capab|capac|occup|recov|anticip|particip|principl|discipl)", r"^(cap$|cape|capital_no|captain_no|escape)"),
    ("tain", "ten / tain / tin", "ถือ, เก็บไว้, ต่อเนื่อง", "root", r"(tain|contin|maint|entertain|detain|retain|obtain|contain|sustain|attain|pertain|tenan|tenac|abst)", r"^(mountain|fountain|curtain|certain|captain|britain)"),
    ("vent", "ven / vent", "มา, เกิดขึ้น", "root", r"(vent|ven[eu]|avenu|conven|interven|prevent|invent|event|advent|revenu|souvenir)", r"^(seven|eleven|oven|even|heaven|raven)"),
    ("act", "act / ag", "ทำ, ขับเคลื่อน", "root", r"(^act|react|interac|transac|enact|exact|agent|agenc|agend|agil|navig)", r"^(fact|tract|contract|attract|distract|extract|impact|compact|contact|intact|tact)"),
    ("mov", "mov / mot / mob", "เคลื่อนไหว", "root", r"(mov|mot[aeio]|mob[il]|moment|motor|emot|promot|remot|demot)", r"^(mother|moth|smooth)"),
    ("sign", "sign", "สัญลักษณ์, เครื่องหมาย", "root", r"(sign)", None),
    ("log", "log / loqu", "คำพูด, เหตุผล, วิชา", "root", r"(log[iyc]|logu|loqu|eloqu|colloqu)", r"^(long|along|belong|clog|blog_no|frog)"),
    ("graph", "graph / gram", "เขียน, วาด, บันทึก", "root", r"(graph|gram)", r"^(grand|grant|grass|grab)"),
    ("fin", "fin", "สิ้นสุด, ขอบเขต", "root", r"(^fin[aei]|defin|infin|refin|confin|final|financ)", r"^(find|finger|finish_no)"),
    ("cred", "cred", "เชื่อ, ไว้วางใจ", "root", r"(cred|grant_no)", None),
    ("sens", "sens / sent", "รู้สึก, สัมผัส", "root", r"(sens|sent[aei]|consent|resent|dissent|scent)", r"^(present|absent|represent|essential|sentence_no)"),
    ("val", "val / vail", "คุณค่า, แข็งแรง", "root", r"(valu|valid|avail|prevail|evalu|equival|valian|valor)", r"^(valley|valve)"),
    ("serv", "serv", "รับใช้, รักษาไว้", "root", r"(serv)", None),
    ("cur", "cur / curs / cours", "วิ่ง, ไหล, ดูแล", "root", r"(curr|curs|cours|occur|recur|incur|excurs|secur|accur|curio|cure|corridor)", r"^(curtain|curve|curl|curry|curse)"),
    ("ced", "ced / ceed / cess", "ไป, ยอม, ผ่าน", "root", r"(ced[aei]|ceed|cess|acced|exced|preced|proced|succeed|reced|access|process|success|excess|necess|ancest)", r"^(cedar)"),
    ("clud", "clud / clus / clos", "ปิด, กักเก็บ", "root", r"(clud|clus|clos|includ|exclud|conclud|disclos|enclos)", r"^(cloth|cloud)"),
    ("ject", "ject", "โยน, พุ่ง, ขว้าง", "root", r"(ject)", None),
    ("pel", "pel / puls", "ผลัก, ขับดัน", "root", r"(pel$|pell|puls|appeal|compel|expel|impel|propel|repel)", r"^(spell|pellet|pelvis)"),
    ("pend", "pend / pens", "แขวน, ชั่งน้ำหนัก, จ่าย", "root", r"(pend|pens|depend|independ|suspend|expend|spend|compens|dispens|expens|pensi)", r"^(pencil|open|happen|pen$)"),
    ("plic", "plic / ply / plex", "พับ, ซ้อน, เกี่ยวพัน", "root", r"(plic|plex|ploy|apply|imply|reply|comply|supply|multipl|simpl|complex|duplic|explic|implic|complic|employ|deploy)", r"^(play|display|player)"),
    ("rupt", "rupt", "แตก, หัก, ขาด", "root", r"(rupt)", None),
    ("sect", "sect / seg", "ตัด, แบ่งส่วน", "root", r"(sect|segm)", r"^(insect_no)"),
    ("sequ", "sequ / secut / suit", "ตาม, ต่อเนื่อง", "root", r"(sequ|secut|pursue|pursuit|ensu|suitor|execut|prosecut|consequ|subsequ)", r"^(suit$|suitcase)"),
    ("solv", "solv / solut", "ละลาย, แก้ไข, ปลดปล่อย", "root", r"(solv|solut)", None),
    ("spir", "spir", "หายใจ, จิตวิญญาณ", "root", r"(spir)", None),
    ("tend", "tend / tens / tent", "ยืด, มุ่งไป, ตั้งใจ", "root", r"(tend|tens|tent[aei]|attend|extend|intend|pretend|contend|intens|extens|attent|intent|potenti)", r"^(tent$|tenth|content_no)"),
    ("voc", "voc / vok", "เสียง, เรียก", "root", r"(voc|vok|voic|advoc|provok|evok|invok|revok|vocab|vow)", None),
    ("volv", "volv / volut", "ม้วน, หมุนวน", "root", r"(volv|volut)", None),
    ("aud", "aud / audit", "ได้ยิน, ฟัง", "root", r"(aud[aei]|obey|obedien)", None),
    ("bio", "bio / viv / vit", "ชีวิต, มีชีวิต", "root", r"(bio|viv|vit[aei]|surviv|reviv)", r"^(invite|invit|evit)"),
    ("chron", "chron / temp", "เวลา, ยุคสมัย", "root", r"(chron|tempor|contempor)", r"^(temper|tempt|temple|attempt)"),
    ("civ", "civ / cit", "พลเมือง, เมือง", "root", r"(civ|citiz|city|civic)", r"^(excite|recite|cite)"),
    ("claim", "claim / clam", "ร้องเรียก, ประกาศ", "root", r"(claim|clam)", r"^(clamp|clam$)"),
    ("cogn", "cogn / gnos / not", "รู้, จดจำ, สังเกต", "root", r"(cogn|gnos|notic|notif|notab|notor|annot|denot|connot|ignor|recogn)", r"^(nothing|knot|not$)"),
    ("corp", "corp", "ร่างกาย, องค์กร", "root", r"(corp)", None),
    ("crea", "crea / cresc", "สร้าง, เติบโต", "root", r"(crea|increas|decreas|recreat|concret|recruit)", r"^(cream|crease)"),
    ("cult", "cult", "เพาะปลูก, วัฒนธรรม", "root", r"(cult)", None),
    ("dem", "dem / pop", "ประชาชน, ผู้คน", "root", r"(democ|demog|epidem|pandem|popul|public_no)", r"^(pop$|popcorn|demon)"),
    ("dom", "dom", "บ้าน, ปกครอง, เหนือกว่า", "root", r"(domes|domin|domain|kingdom|freedom_no)", r"^(random|seldom|wisdom|boredom|freedom)"),
    ("equ", "equ", "เท่ากัน, สมดุล", "root", r"(equ[aei]|adequat)", r"^(equip)"),
    ("fid", "fid", "ศรัทธา, ความไว้ใจ", "root", r"(fid[aei]|confid|defy|faith)", r"^(fiddle)"),
    ("flu", "flu / flux", "ไหล, คล่องแคล่ว", "root", r"(flu[aei]|flux|influen|afflu|superflu)", r"^(fluffy|flute)"),
    ("fort", "fort / forc", "แข็งแกร่ง, พลัง", "root", r"(fort[aei]|forc|comfort|effort|enforc|reinforc)", r"^(forty|fourteen|fourth|fortune_no)"),
    ("frag", "frag / fract", "แตกหัก, เศษส่วน", "root", r"(frag|fract|infring)", None),
    ("fund", "fund / found", "รากฐาน, ก่อตั้ง", "root", r"(fund|foundat|profound|founder)", r"^(found$)"),
    ("gen", "gen", "กำเนิด, เชื้อสาย, ชนิด", "root", r"(gener|genet|genui|gender|genius|gentle|oxygen|hydrogen|origin_no|engender|indigen)", r"^(agent|agency|agenda|urgent|legend|oxygen_no)"),
    ("grad", "grad / gress", "ก้าว, ระดับ", "root", r"(grad|gress|degre|ingredien)", None),
    ("grat", "grat / grac", "ยินดี, ขอบคุณ, สง่างาม", "root", r"(grat|grac|agre|disagre)", r"^(great|grate$)"),
    ("hab", "hab / hib", "มี, อาศัยอยู่, แสดงออก", "root", r"(habit|hibit|exhibit|prohibit|inhibit|rehab|abilit)", None),
    ("jur", "jur / just / jud", "กฎหมาย, ยุติธรรม, ตัดสิน", "root", r"(jur|just|judg|judic|prejud|adjust|injur)", None),
    ("lab", "lab", "ทำงาน, ออกแรง", "root", r"(labor|labour|collab|elabor)", r"^(label|slab|blab)"),
    ("lect", "lect / leg", "เลือก, อ่าน, รวบรวม", "root", r"(lect|eligib|intellig|neglig|dilig|legib|legend)", r"^(electr|leg$|legal|legacy)"),
    ("lib", "lib", "อิสระ, ปลดปล่อย", "root", r"(liber|deliv)", r"^(library|libra)"),
    ("loc", "loc", "สถานที่, ตำแหน่ง", "root", r"(loc[aei]|allocat|relocat)", r"^(lock|block|clock|flock|shock)"),
    ("lum", "lum / luc / photo", "แสงสว่าง", "root", r"(lum|luc[ei]|photo|illustr|translucent)", r"^(clumsy|plumb|slum|luck)"),
    ("man", "man / manu", "มือ, จัดการ", "root", r"(manag|manu|maint_no|command|demand|recommend|manipul|manuscript)", r"^(man$|many|woman|human|roman|german|demand_no)"),
    ("med", "med / mid", "กลาง, รักษา", "root", r"(medi[aei]|middl|intermed|immediat|remed|medicin|medical)", r"^(medal)"),
    ("mem", "mem / ment", "ความจำ, จิตใจ", "root", r"(memor|rememb|mental|mention|comment|remind)", r"^(element|moment|segment|document|argument|apartment|department|government|environment|equipment|experiment|instrument|management|movement|payment|statement|treatment)"),
    ("merg", "merg / mers", "จม, ผสาน", "root", r"(merg|mers)", None),
    ("metr", "metr / meter / mens", "วัด, ขนาด", "root", r"(metr|meter|metre|measur|dimens|immens)", r"^(cement|comment)"),
    ("migr", "migr", "ย้ายถิ่น, อพยพ", "root", r"(migr)", None),
    ("min", "min", "เล็ก, น้อย, ต่ำสุด", "root", r"(minim|minor|minus|diminish|minist|administ|promin|emin)", r"^(mind|mine|mineral|mint|minute_no|vitamin|remind|determin|eliminat)"),
    ("mod", "mod", "รูปแบบ, ปรับแต่ง, พอดี", "root", r"(mod[aei]|accommod|commod)", r"^(mood)"),
    ("mort", "mort", "ความตาย, สิ้นสุด", "root", r"(mort|murder)", r"^(mortar)"),
    ("mut", "mut", "เปลี่ยนแปลง, สับเปลี่ยน", "root", r"(mut[aei]|commut|mutual)", r"^(mute|mutter)"),
    ("nat", "nat / nasc", "เกิด, ธรรมชาติ", "root", r"(natur|nation|nativ|innat|pregnan|renaiss)", r"^(donate|senate|alternate|fascinate|dominate|eliminate|coordinate|combination|destination|explanation|imagination)"),
    ("nav", "nav / naut", "เรือ, เดินทาง", "root", r"(nav|naut|navy)", None),
    ("nom", "nom / nym", "ชื่อ, กฎเกณฑ์", "root", r"(nomin|nym|econom|autonom|astron|phenomen|renown|anonym|synonym)", r"^(venom)"),
    ("nov", "nov / neo", "ใหม่, ริเริ่ม", "root", r"(nov[aei]|renew|innov|renovat|^neo)", r"^(november)"),
    ("num", "num", "จำนวน, ตัวเลข", "root", r"(num[be]|numer)", r"^(numb)"),
    ("ord", "ord", "ลำดับ, ระเบียบ, คำสั่ง", "root", r"(ord[aei]|coordin|ordin|extraordin|subordin)", r"^(word|sword|lord|cord|record|afford|border|award)"),
    ("orig", "orig", "จุดเริ่มต้น, กำเนิด", "root", r"(orig)", None),
    ("part", "part", "ส่วน, แบ่งปัน", "root", r"(part|apart|depart|impart|particip|parcel|portion)", r"^(party_no)"),
    ("pass", "pass / path", "ความรู้สึก, ผ่าน, ทนทุกข์", "root", r"(passion|compass|sympath|empath|path[eo]|patien|passiv|bypass|surpass|passage|passeng)", r"^(past|paste|path$)"),
    ("patr", "patr / matr", "พ่อ, แม่, บ้านเกิด", "root", r"(patr|matr|patern|matern|patri|patron|pattern)", None),
    ("ped", "ped / pod", "เท้า, เดิน", "root", r"(ped[aei]|pod|expedit|imped|pedestr)", r"^(speed|spend|depend|suspend)"),
    ("phon", "phon / son", "เสียง", "root", r"(phon|symph|son[aei]|reson|person_no)", r"^(son$|soon|lesson|prison|poison|season|reason|person|comparison)"),
    ("plac", "plac / pleas", "พอใจ, สงบ", "root", r"(pleas|complac|placat|pleasant)", r"^(place|replace|displace)"),
    ("plen", "plen / plet", "เต็ม, สมบูรณ์", "root", r"(plen|plet|complet|deplet|supplem|implem|accompli|comply_no)", r"^(planet|plant|plate)"),
    ("pol", "pol / polis", "เมือง, การปกครอง", "root", r"(polit|polic|metropol|cosmopol)", r"^(pole|polish|polar|pollen)"),
    ("pot", "pot / poss", "พลัง, ความสามารถ", "root", r"(possib|possess|potent|power)", r"^(pot$|potato|spot|spot)"),
    ("prim", "prim / prin", "อันดับแรก, หลัก", "root", r"(prim|princ|prior|premier)", r"^(print|sprint)"),
    ("priv", "priv / prop", "ส่วนตัว, เหมาะสม, ทรัพย์สิน", "root", r"(priv|proper|appropri|properti|depriv)", r"^(propos|propag)"),
    ("prob", "prob / prov", "พิสูจน์, ทดสอบ", "root", r"(prob|prov[aei]|approv|improv|disprov)", r"^(provid|provis|provinc|provok)"),
    ("psych", "psych", "จิตใจ, ความคิด", "root", r"(psych)", None),
    ("pub", "pub", "สาธารณะ, ผู้คน", "root", r"(publ|republ)", r"^(pub$)"),
    ("put", "put", "คิด, คำนวณ, โต้แย้ง", "root", r"(comput|disput|reput|deput|imput)", r"^(put$|input|output)"),
    ("quer", "quer / quir / quest", "ถาม, แสวงหา", "root", r"(quer|quir|quest|acquir|inquir|requir|conquer|exquis)", None),
    ("reg", "reg / rect", "ตรง, ถูกต้อง, ปกครอง", "root", r"(regul|regim|region|direct|correct|erect|rectang|reign|royal)", r"^(regret|regard|secret|wreck)"),
    ("sacr", "sacr / sanct", "ศักดิ์สิทธิ์", "root", r"(sacr|sanct|saint)", None),
    ("sat", "sat", "พอเพียง, อิ่ม", "root", r"(satisf|satur|asset)", r"^(sat$|saturday|satellite)"),
    ("sci", "sci", "รู้, วิทยาศาสตร์", "root", r"(scien|consci|unconsci)", r"^(sciss)"),
    ("scop", "scop", "ส่องดู, ขอบเขต", "root", r"(scop)", None),
    ("sim", "sim / sembl", "คล้าย, เหมือนกัน", "root", r"(simil|simul|sembl|assemb|resemb|simult)", r"^(simple|simply)"),
    ("soc", "soc", "สังคม, เพื่อนร่วมกลุ่ม", "root", r"(soci|associ)", r"^(sock|soccer)"),
    ("spec", "spec", "ชนิด, เฉพาะเจาะจง", "root", r"(speci[aei]|specif|specim|special)", r"^(spect|inspect|respect|expect|suspect|aspect|perspect)"),
    ("sum", "sum / sumpt", "รวม, ใช้, ยอดสูงสุด", "root", r"(assum|consum|presum|resum|summar|summit|sumpt)", r"^(summer)"),
    ("tact", "tact / tang / teg", "สัมผัส, แตะต้อง, สมบูรณ์", "root", r"(tact|tang|integ|contag|attain_no|intact|contact|impact_no)", r"^(tactic_no|attack|stack)"),
    ("tech", "tech", "ทักษะ, ศิลปะ, เทคโนโลยี", "root", r"(tech)", None),
    ("term", "term", "ขอบเขต, จุดสิ้นสุด, คำศัพท์", "root", r"(term|determin)", None),
    ("terr", "terr / geo", "ผืนดิน, โลก", "root", r"(territ|terrai|mediterr|geog|geol|geom)", r"^(terrible|terrify|terror|terrace_no)"),
    ("test", "test", "พยาน, ทดสอบ", "root", r"(test|contest|protest|attest|detest|testim)", r"^(latest|greatest|fastest|honest|forest|interest|harvest|modest|digest|suggest|invest|request)"),
    ("text", "text", "ทอ, ข้อความ, บริบท", "root", r"(text)", None),
    ("tort", "tort", "บิด, เปลี่ยนรูป", "root", r"(tort|distort|retort|torch)", None),
    ("trib", "trib", "ให้, จ่าย, แบ่งปัน", "root", r"(trib)", None),
    ("turb", "turb", "ปั่นป่วน, รบกวน", "root", r"(turb)", None),
    ("uni", "uni / mono / sol", "หนึ่งเดียว, รวมเป็นหนึ่ง", "root", r"(^uni|reuni|mono|solit|sole$|solo|solid_no|isolat|desolat|consolid)", r"^(unimport|unintend|uninform|uninterest|uninvit|union_no)"),
    ("urb", "urb", "เขตเมือง", "root", r"(urb)", r"^(disturb|curb|herb|blurb|turbo)"),
    ("vac", "vac / van / void", "ว่างเปล่า", "root", r"(vac[aei]|vanish|avoid|void|evacu)", r"^(advanc|van$|vanilla|advantage)"),
    ("var", "var", "หลากหลาย, แปรเปลี่ยน", "root", r"(vari|vary|invari)", r"^(harvest|starv)"),
    ("ver", "ver", "ความจริง", "root", r"(verif|verdict|very_no|truth_no)", r"^(every|never|over|cover|river|fever|silver|deliver|discover|recover|reverse|version|vertical|convert|divert|advert|govern|several|severe)"),
    ("via", "via / vey", "เส้นทาง, ถนน", "root", r"(^via$|obviou|previou|deviat|convey|voyag|trivi)", r"^(heavy|survey)"),
    ("vict", "vict / vinc", "ชนะ, พิชิต", "root", r"(vict|vinc|convinc|provinc_no|evict)", None),
    ("vol", "vol", "ความปรารถนา, สมัครใจ", "root", r"(volunt|benevol)", r"^(volume|involve|evolve|revolve|revolution|revolt|violent|violin)"),

    # --- 20 High-Impact Prefixes & Suffixes (Total = 150) ---
    ("suf_ous", "-ous", "มีลักษณะ, เต็มไปด้วย (คำคุณศัพท์)", "affix", r"[a-z]{3,}ous$", None),
    ("suf_tion", "-tion / -sion", "การกระทำ, สภาวะ (คำนาม)", "affix", r"[a-z]{3,}(tion|sion)$", None),
    ("suf_ment", "-ment", "ผลลัพธ์, กระบวนการ (คำนาม)", "affix", r"[a-z]{3,}ment$", None),
    ("suf_able", "-able / -ible", "สามารถทำได้ (คำคุณศัพท์)", "affix", r"[a-z]{3,}(able|ible)$", r"^(table|cable|fable|label|stable|bible)"),
    ("suf_ity", "-ity / -ety", "คุณสมบัติ, สภาวะ (คำนาม)", "affix", r"[a-z]{3,}(ity|ety)$", r"^(city|pity)"),
    ("suf_ive", "-ive", "มีแนวโน้ม, ลักษณะ (คำคุณศัพท์)", "affix", r"[a-z]{3,}ive$", r"^(live|give|five|dive|hive|drive|alive|arrive|survive|archive)"),
    ("suf_al", "-al / -ial", "เกี่ยวข้องกับ (คำคุณศัพท์)", "affix", r"[a-z]{4,}(al|ial)$", r"^(animal|hospital|capital|metal|petal|medal|pedal|canal|signal|final_no|journal|scandal|sandal|material_no)"),
    ("suf_ance", "-ance / -ence", "สภาวะ, คุณสมบัติ (คำนาม)", "affix", r"[a-z]{3,}(ance|ence)$", r"^(dance|chance|glance|france|fence|hence|pence|sense)"),
    ("suf_ize", "-ize / -ise / -ify", "ทำให้กลายเป็น (คำกริยา)", "affix", r"[a-z]{3,}(ize|ise|ify)$", r"^(size|prize|rise|wise|noise|arise|advise|revise|surprise|exercise|promise|otherwise|likewise)"),
    ("suf_ful", "-ful / -less", "เต็มไปด้วย / ปราศจาก", "affix", r"[a-z]{3,}(ful|less)$", r"^(bless|dress|press|guess|chess|stress|unless)"),
    ("suf_ist", "-ist / -ism", "ผู้เชี่ยวชาญ / แนวคิดลัทธิ", "affix", r"[a-z]{3,}(ist|ism)$", r"^(list|fist|mist|twist|wrist|exist|insist|resist|assist|consist|persist)"),
    ("suf_ship", "-ship / -hood", "สถานะ, ความสัมพันธ์", "affix", r"[a-z]{3,}(ship|hood)$", None),
    ("pre_re", "re-", "อีกครั้ง, ย้อนกลับ", "affix", r"^re[a-z]{4,}", r"^(reach|react_no|ready|real|reason|recent|recipe|record_no|red|region|regular|relax|relevant|relief|religion|rely|remain|remember_no|rent|repeat_no|rescue|research_no|resemble|reserve_no|resident|resign|resist_no|resort|resource|respect_no|respond|rest|result|retail|retain_no|retire|return_no|reveal|revenge|revenue|reverse_no|review_no|revise_no|reward)"),
    ("pre_un", "un- / dis-", "ไม่, ตรงข้าม, ยกเลิก", "affix", r"^(un|dis)[a-z]{4,}", r"^(under|understand|union|unique|unit|unite|universe|university|until|uncle|discount_no|discover_no|discuss|disease|dish|disk|display_no|distance|distinct|district)"),
    ("pre_in", "in- / im- / il- / ir-", "ไม่, เข้าไปข้างใน", "affix", r"^(in|im|il|ir)[a-z]{4,}", r"^(inch|income_no|increase_no|indeed|index|indian|indicate_no|individual|indoor|industry|infant|infect|influence_no|inform_no|initial|injure|inner|innocent|input|insect|insert|inside|insist|inspect|inspire|install|instance|instant|instead|institute|instruct|instrument|insurance|intelligent|intend|intense|interest|internal|internet|interpret|interrupt|interval|interview|into|introduce|invade|invent|invest|invite|involve|image|imagine|impact|import|important|impose|impress|improve|island|iron)"),
    ("pre_con", "con- / com- / col-", "ร่วมกัน, ด้วยกัน", "affix", r"^(con|com|col)[a-z]{4,}", r"^(concert|concrete|condition|conduct_no|conference_no|confess|confident|confirm|conflict|confuse|connect_no|conscious|consent|consequence|consider|consist_no|constant|construct_no|consult|consume|contact_no|contain_no|contemporary|content|contest|context|continent|continue|contract_no|contrast|contribute|control|convenient|convention|conversation|convert|convince|comedy|comfort|command|comment|commercial|commit|committee|common|communicate|community|company|compare|compete|complain|complete|complex|complicate|component|compose|compound|comprehensive|comprise|compromise|computer|cold|collapse|collar|colleague|collect|college|color|colour|column)"),
    ("pre_pro", "pro- / pre-", "ก่อน, ไปข้างหน้า, สนับสนุน", "affix", r"^(pro|pre)[a-z]{4,}", r"^(problem|proud|prove|pretty|price|pride|priest|primary|prime|prince|princess|principal|principle|print|prior|prison|private|prize)"),
    ("pre_ex", "ex- / e-", "ออก, ภายนอก", "affix", r"^ex[a-z]{3,}", r"^(exact|exam|example|excellent|except|exchange|excite|excuse|execute|exercise|exist|extra|extreme)"),
    ("pre_trans", "trans- / inter-", "ข้าม, ระหว่าง", "affix", r"^(trans|inter)[a-z]{3,}", None),
    ("pre_sub", "sub- / super- / over-", "ใต้, เหนือ, เกิน", "affix", r"^(sub|super|over)[a-z]{3,}", r"^(subject_no|overall_no)"),
]

# คำที่รากศัพท์ไม่ตรงตัวสะกดตรงๆ — ล็อกรากแม่นยำ 100%
CURATED_ROOT_OVERRIDES: Dict[str, Tuple[str, str]] = {
    "understand": ("sta", "under- (ใต้) + stand (ยืน) → ยืนอยู่ท่ามกลาง/เข้าใจ"),
    "system": ("sta", "syn- (ร่วม) + sta (ตั้งอยู่) → สิ่งที่ตั้งประกอบเป็นระบบ"),
    "establish": ("sta", "e- + sta (ตั้งมั่น) → ก่อตั้งให้มั่นคง"),
    "distance": ("sta", "dis- (แยก) + sta (ยืน) → ระยะห่างที่ยืนแยกกัน"),
    "circumstance": ("sta", "circum- (รอบ) + sta (ยืน) → สภาพการณ์รอบตัว"),
    "substance": ("sta", "sub- (ใต้) + sta (ยืน) → สสาร/แก่นแท้"),
    "destroy": ("struct", "de- (ลง) + stru (สร้าง) → รื้อถอนทำลาย"),
    "industry": ("struct", "indu- (ภายใน) + stru (สร้าง) → ความขยัน/อุตสาหกรรม"),
    "instrument": ("struct", "in- + stru (สร้าง) + -ment → เครื่องมือ"),
    "receive": ("cept", "re- (กลับ) + ceiv (รับ) → ได้รับ"),
    "perceive": ("cept", "per- (ตลอด) + ceiv (จับ/รับ) → รับรู้"),
    "deceive": ("cept", "de- (ออก) + ceiv (จับ) → หลอกลวง"),
    "accept": ("cept", "ac- (เข้าหา) + cept (รับ) → ยอมรับ"),
    "except": ("cept", "ex- (ออก) + cept (จับ) → ยกเว้น"),
    "concept": ("cept", "con- (ร่วม) + cept (จับความคิด) → แนวคิด"),
    "occupy": ("cept", "ob- + cap (จับครอง) → ครอบครอง"),
    "provide": ("vis", "pro- (ล่วงหน้า) + vid (เห็น) → จัดเตรียมให้"),
    "evidence": ("vis", "e- (ออก) + vid (เห็นชัด) → หลักฐาน"),
    "advice": ("vis", "ad- (สู่) + vis (มุมมอง) → คำแนะนำ"),
    "survey": ("vis", "sur- (เหนือ) + vey/vis (มองดู) → สำรวจ"),
    "review": ("vis", "re- (อีกครั้ง) + view (มอง) → ทบทวน"),
    "envy": ("vis", "in- (จ้อง) + vid (มอง) → อิจฉา"),
    "prefer": ("fer", "pre- (ก่อน) + fer (นำมา) → ชอบมากกว่า"),
    "refer": ("fer", "re- (กลับ) + fer (นำมา) → อ้างถึง"),
    "offer": ("fer", "ob- (ต่อหน้า) + fer (นำมา) → เสนอให้"),
    "suffer": ("fer", "sub- (ใต้) + fer (แบกรับ) → ทนทุกข์"),
    "differ": ("fer", "dis- (แยก) + fer (นำ) → แตกต่าง"),
    "transfer": ("fer", "trans- (ข้าม) + fer (นำมา) → โอนย้าย"),
    "conference": ("fer", "con- (ร่วม) + fer (นำมา) → การประชุม"),
    "translate": ("fer", "trans- (ข้าม) + lat (นำมา) → แปลภาษา"),
    "relate": ("fer", "re- (กลับ) + lat (นำมา) → เชื่อมโยง"),
    "purpose": ("pos", "pro- (ข้างหน้า) + pos (วาง) → จุดประสงค์"),
    "suppose": ("pos", "sub- (ใต้) + pos (วาง) → สมมติ"),
    "opposite": ("pos", "ob- (ต้าน) + pos (วาง) → ตรงข้าม"),
    "component": ("pos", "com- (ร่วม) + pon (วาง) → ส่วนประกอบ"),
    "opportunity": ("port", "ob- (เข้าหา) + port (ท่าเรือ) → โอกาส"),
    "important": ("port", "im- (เข้า) + port (นำมา) → สำคัญ"),
    "report": ("port", "re- (กลับ) + port (นำมา) → รายงาน"),
    "support": ("port", "sub- (ใต้) + port (แบก) → สนับสนุน"),
    "education": ("duc", "e- (ออก) + duc (นำทาง) → การศึกษา"),
    "produce": ("duc", "pro- (ข้างหน้า) + duc (นำ) → ผลิต"),
    "reduce": ("duc", "re- (กลับ) + duc (นำ) → ลดลง"),
    "introduce": ("duc", "intro- (เข้าใน) + duc (นำ) → แนะนำ"),
    "conduct": ("duc", "con- (ร่วม) + duct (นำทาง) → ดำเนินการ"),
    "describe": ("scrib", "de- (ลง) + scrib (เขียน) → บรรยาย"),
    "subscribe": ("scrib", "sub- (ใต้) + scrib (เขียนชื่อ) → สมัครรับ"),
    "prescribe": ("scrib", "pre- (ก่อน) + scrib (เขียน) → สั่งจ่ายยา"),
    "predict": ("dict", "pre- (ก่อน) + dict (พูด) → ทำนาย"),
    "indicate": ("dict", "in- (สู่) + dic (ชี้/กล่าว) → บ่งชี้"),
    "contradict": ("dict", "contra- (ต้าน) + dict (พูด) → ขัดแย้ง"),
    "progress": ("grad", "pro- (ข้างหน้า) + gress (ก้าว) → ความก้าวหน้า"),
    "aggressive": ("grad", "ad- (เข้าหา) + gress (ก้าว) → ก้าวร้าว"),
    "graduate": ("grad", "grad (ระดับขั้น) → จบการศึกษา"),
    "degree": ("grad", "de- + grad (ขั้น) → ระดับ/ปริญญา"),
    "obvious": ("via", "ob- (ขวาง) + via (ทาง) → เห็นได้ชัด"),
    "previous": ("via", "pre- (ก่อน) + via (ทาง) → ก่อนหน้า"),
    "convey": ("via", "con- (ร่วม) + via (ทาง) → สื่อสาร/ลำเลียง"),
    "voyage": ("via", "via (เส้นทาง) → การเดินทางไกล"),
    "succeed": ("ced", "sub- (ถัดไป) + ced (เดินไป) → ประสบความสำเร็จ"),
    "process": ("ced", "pro- (ข้างหน้า) + cess (เดินไป) → กระบวนการ"),
    "access": ("ced", "ad- (เข้าหา) + cess (เดินไป) → การเข้าถึง"),
    "necessary": ("ced", "ne- (ไม่) + cess (ถอย) → จำเป็น"),
    "discover": ("vert", "dis- (เปิด) + cover → ค้นพบ"),
    "convince": ("vict", "con- (อย่างเต็มที่) + vinc (ชนะ) → โน้มน้าวใจ"),
    "survive": ("bio", "sur- (เหนือ) + viv (มีชีวิต) → รอดชีวิต"),
    "revive": ("bio", "re- (อีกครั้ง) + viv (มีชีวิต) → ฟื้นคืนชีพ"),
    "vital": ("bio", "vit (ชีวิต) + -al → สำคัญยิ่งยวด"),
}

PREFIX_BREAKDOWN = [
    ("counter", "โต้กลับ/ต้าน"), ("circum", "รอบๆ"), ("contra", "ตรงข้าม/ขัดแย้ง"),
    ("trans", "ข้าม/เปลี่ยนผ่าน"), ("inter", "ระหว่างกัน"), ("super", "เหนือกว่า/ยิ่งใหญ่"),
    ("under", "ใต้/ต่ำกว่า"), ("over", "เกิน/เหนือ"), ("extra", "นอกเหนือ/พิเศษ"),
    ("intro", "เข้าไปภายใน"), ("retro", "ย้อนหลัง"), ("multi", "หลากหลาย"),
    ("micro", "เล็กมาก"), ("macro", "ขนาดใหญ่"), ("hyper", "มากเกินไป"),
    ("anti", "ต่อต้าน"), ("auto", "อัตโนมัติ/ตนเอง"), ("tele", "ระยะไกล"),
    ("semi", "กึ่ง/ครึ่ง"), ("post", "ภายหลัง"), ("fore", "ล่วงหน้า/ด้านหน้า"),
    ("pre", "ก่อน/ล่วงหน้า"), ("pro", "ข้างหน้า/สนับสนุน"), ("sub", "ใต้/ย่อย/รอง"),
    ("dis", "ไม่/แยกออก/ยกเลิก"), ("mis", "ผิดพลาด"), ("non", "ไม่/ปราศจาก"),
    ("con", "ร่วมกัน/ทั้งหมด"), ("com", "ร่วมกัน/ทั้งหมด"), ("col", "ร่วมกัน"),
    ("cor", "ร่วมกัน"), ("syn", "ร่วมกัน"), ("sym", "ร่วมกัน"), ("co", "ร่วมกัน"),
    ("ex", "ออก/พ้น/อดีต"), ("re", "อีกครั้ง/ย้อนกลับ"), ("un", "ไม่/ตรงข้าม"),
    ("in", "ใน/ไม่"), ("im", "ใน/ไม่"), ("il", "ไม่"), ("ir", "ไม่"),
    ("de", "ลง/ลด/แยกออก"), ("ad", "เข้าสู่/มุ่งไป"), ("ac", "เข้าสู่"),
    ("af", "เข้าสู่"), ("ag", "เข้าสู่"), ("ap", "เข้าสู่"), ("as", "เข้าใกล้"),
    ("at", "เข้าหา"), ("ab", "ออกจาก"), ("per", "ตลอด/ทะลุผ่าน"),
    ("ob", "ต้าน/เข้าหา"), ("op", "ต้าน/ตรงข้าม"), ("en", "ทำให้เป็น"), ("em", "ทำให้เป็น"),
    ("bi", "สอง"), ("tri", "สาม"), ("uni", "หนึ่งเดียว"),
]

SUFFIX_BREAKDOWN = [
    ("ation", "การกระทำ/กระบวนการ (n.)"), ("ition", "การกระทำ/สภาวะ (n.)"),
    ("tion", "การกระทำ/สภาวะ (n.)"), ("sion", "การกระทำ/สภาวะ (n.)"),
    ("ment", "ผลลัพธ์/กระบวนการ (n.)"), ("ness", "ความ/สภาพ (n.)"),
    ("ity", "คุณสมบัติ/สภาวะ (n.)"), ("ety", "คุณสมบัติ (n.)"),
    ("ance", "สภาวะ/คุณภาพ (n.)"), ("ence", "สภาวะ/คุณภาพ (n.)"),
    ("ancy", "สถานะ (n.)"), ("ency", "สถานะ (n.)"),
    ("able", "สามารถทำได้ (adj.)"), ("ible", "สามารถทำได้ (adj.)"),
    ("ious", "เต็มไปด้วย (adj.)"), ("eous", "มีลักษณะ (adj.)"), ("ous", "มีลักษณะ (adj.)"),
    ("tive", "มีแนวโน้ม (adj.)"), ("sive", "มีแนวโน้ม (adj.)"), ("ive", "ลักษณะ/แนวโน้ม (adj.)"),
    ("ical", "เกี่ยวข้องกับ (adj.)"), ("ial", "เกี่ยวข้องกับ (adj.)"), ("al", "เกี่ยวข้องกับ (adj.)"),
    ("ary", "เกี่ยวข้องกับ (adj./n.)"), ("ory", "สถานที่/เกี่ยวกับ (adj./n.)"),
    ("ant", "ผู้กระทำ/มีลักษณะ (n./adj.)"), ("ent", "ผู้กระทำ/มีลักษณะ (n./adj.)"),
    ("ful", "เต็มไปด้วย (adj.)"), ("less", "ปราศจาก (adj.)"),
    ("ize", "ทำให้กลายเป็น (v.)"), ("ise", "ทำให้กลายเป็น (v.)"), ("ify", "ทำให้กลายเป็น (v.)"),
    ("ate", "กระทำ/มีสถานะ (v./adj.)"), ("ist", "ผู้เชี่ยวชาญ/ผู้ยึดถือ (n.)"),
    ("ism", "แนวคิด/ลัทธิ (n.)"), ("ship", "สถานะ/ความสัมพันธ์ (n.)"),
    ("hood", "ความเป็น/ช่วงวัย (n.)"), ("age", "ผลรวม/สภาวะ (n.)"),
    ("ure", "ผลของการกระทำ (n.)"), ("ic", "ลักษณะเฉพาะ (adj.)"),
    ("er", "ผู้กระทำ/เครื่องมือ (n.)"), ("or", "ผู้กระทำ (n.)"),
    ("ly", "อย่าง/ลักษณะกริยา (adv.)"),
]


# ======================================================================
# 3. ฟังก์ชันจัดการชุดคำศัพท์ต้นทาง (CSV / TXT / Auto-Download)
# ======================================================================
def estimate_cefr(word: str) -> str:
    """ประเมินระดับ CEFR จากความถี่คำ (ใช้เมื่อไฟล์ต้นทางไม่มีคอลัมน์ cefr)"""
    if zipf_frequency is not None:
        z = zipf_frequency(word, "en")
        if z >= 5.2:
            return "A1"
        if z >= 4.5:
            return "A2"
        if z >= 3.8:
            return "B1"
        return "B2"
    return "B1"


def download_oxford_3000(save_path: str = "oxford_3000_auto.csv") -> Optional[pd.DataFrame]:
    """พยายามดาวน์โหลดรายชื่อ Oxford 3000 อัตโนมัติจากแหล่ง Open-source"""
    print("กำลังดาวน์โหลดชุดคำศัพท์ Oxford 3000 อัตโนมัติ...")
    headers = {"User-Agent": "VocabUniverseBuilder/2.0"}

    for url in OXFORD_3000_URLS:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code != 200 or len(resp.text.strip()) < 500:
                continue

            if url.endswith(".csv"):
                from io import StringIO
                df = pd.read_csv(StringIO(resp.text))
                df = normalize_dataframe(df)
                if len(df) >= 500:
                    df.to_csv(save_path, index=False, encoding="utf-8-sig")
                    print(f"ดาวน์โหลดสำเร็จ ({len(df)} คำ) และบันทึกไว้ที่ {save_path}")
                    return df
            else:
                lines = [
                    re.sub(r"[^a-zA-Z\- ]", "", ln).strip().lower()
                    for ln in resp.text.splitlines()
                ]
                words = [w for w in lines if w and len(w) >= 2 and " " not in w]
                words = list(dict.fromkeys(words))
                if len(words) >= 500:
                    df = pd.DataFrame([
                        {"word": w, "pos": "", "cefr": estimate_cefr(w)}
                        for w in words
                    ])
                    df.to_csv(save_path, index=False, encoding="utf-8-sig")
                    print(f"ดาวน์โหลดสำเร็จ ({len(df)} คำ) และบันทึกไว้ที่ {save_path}")
                    return df
        except Exception:
            continue

    # กรณีดาวน์โหลดจาก GitHub ไม่สำเร็จ สร้างชุด 3,000 คำภาษาอังกฤษยอดนิยมจาก wordfreq อัตโนมัติ (ออฟไลน์ 100%)
    if top_n_list is not None:
        print("เชื่อมต่อ GitHub ไม่ได้ — สร้างชุดคำศัพท์ภาษาอังกฤษ 3,000 คำจากฐานความถี่ wordfreq อัตโนมัติ...")
        raw_top = top_n_list("en", 6500)
        clean_words = []
        seen = set()
        for w in raw_top:
            w = w.strip().lower()
            if re.match(r"^[a-z]{3,18}$", w) and w not in seen:
                seen.add(w)
                clean_words.append(w)
            if len(clean_words) >= 3000:
                break
        df = pd.DataFrame([{"word": w, "pos": "", "cefr": estimate_cefr(w)} for w in clean_words])
        df.to_csv(save_path, index=False, encoding="utf-8-sig")
        print(f"สร้างชุดคำศัพท์ 3,000 คำสำเร็จที่ {save_path}")
        return df

    print("ไม่สามารถเชื่อมต่อแหล่งดาวน์โหลดอัตโนมัติได้ — ใช้ชุดคำศัพท์ตั้งต้นในตัวแทน")
    return None


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """จัดรูปแบบคอลัมน์จาก CSV ที่อาจมีชื่อหัวตารางต่างกัน"""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    # ค้นหาคอลัมน์คำศัพท์
    word_col = next((c for c in ["word", "headword", "vocab", "term", "english"] if c in df.columns), df.columns[0])
    cefr_col = next((c for c in ["cefr", "level", "grade", "difficulty"] if c in df.columns), None)
    pos_col = next((c for c in ["pos", "type", "part_of_speech", "part of speech", "category"] if c in df.columns), None)

    out = pd.DataFrame()
    out["word"] = df[word_col].astype(str).str.strip().str.lower()
    out["word"] = out["word"].str.replace(r"\s+\d+$", "", regex=True)  # ตัดเลขกำกับคำพ้องรูป เช่น "close 1"
    out = out[out["word"].str.match(r"^[a-z][a-z\-]{1,25}$", na=False)]

    if cefr_col:
        out["cefr"] = df.loc[out.index, cefr_col].astype(str).str.strip().str.upper()
        out["cefr"] = out["cefr"].str.extract(r"(A1|A2|B1|B2|C1|C2)", expand=False)
        out["cefr"] = out["cefr"].replace({"C1": "B2", "C2": "B2"})
        out["cefr"] = out.apply(
            lambda r: r["cefr"] if pd.notna(r["cefr"]) else estimate_cefr(r["word"]),
            axis=1,
        )
    else:
        out["cefr"] = out["word"].apply(estimate_cefr)

    if pos_col:
        out["pos"] = df.loc[out.index, pos_col].astype(str).str.strip().replace({"nan": "", "None": ""})
    else:
        out["pos"] = ""

    # กรณีไฟล์เป็น Oxford 5000 (มีคอลัมน์ cefr ครบ A1-C1) และมีคำเกิน 3,200 คำ คัดเฉพาะระดับ A1-B2 (Oxford 3000)
    if cefr_col and len(out) > 3200:
        raw_lvl = df.loc[out.index, cefr_col].astype(str).str.strip().str.upper()
        a1_b2 = out[raw_lvl.str.contains(r"\b(?:A1|A2|B1|B2)\b", regex=True, na=False)]
        if len(a1_b2) >= 2000:
            out = a1_b2

    # เก็บระดับที่ง่ายที่สุดกรณีคำซ้ำ (เช่น A1 ก่อน B1)
    level_order = {"A1": 0, "A2": 1, "B1": 2, "B2": 3}
    out["_ord"] = out["cefr"].map(level_order).fillna(2)
    out = out.sort_values("_ord").drop_duplicates(subset=["word"], keep="first").drop(columns=["_ord"])
    return out.reset_index(drop=True)


def load_wordlist(input_path: Optional[str], limit: int) -> pd.DataFrame:
    """โหลดไฟล์คำศัพท์จากเครื่อง หรือดาวน์โหลดอัตโนมัติ"""
    df: Optional[pd.DataFrame] = None

    if input_path and os.path.exists(input_path):
        if input_path.lower().endswith(".txt"):
            with open(input_path, "r", encoding="utf-8") as f:
                words = [line.strip().lower() for line in f if line.strip()]
            df = pd.DataFrame([{"word": w, "pos": "", "cefr": estimate_cefr(w)} for w in words])
            df = normalize_dataframe(df)
        else:
            df = normalize_dataframe(pd.read_csv(input_path))
    elif os.path.exists("oxford_3000.csv"):
        df = normalize_dataframe(pd.read_csv("oxford_3000.csv"))
    elif os.path.exists("oxford_3000_auto.csv"):
        df = normalize_dataframe(pd.read_csv("oxford_3000_auto.csv"))
    else:
        df = download_oxford_3000("oxford_3000_auto.csv")

    if df is None or df.empty:
        df = pd.DataFrame(FALLBACK_STARTER_WORDS, columns=["word", "pos", "cefr"])

    if limit and limit > 0:
        df = df.head(limit).reset_index(drop=True)
    return df


# ======================================================================
# 4. การจัดกลุ่มรากศัพท์ + ถอดโครงสร้างคำ (Morphological Analysis)
# ======================================================================
COMPILED_RULES = [
    (
        rid, label, meaning, rtype,
        re.compile(inc, re.IGNORECASE),
        re.compile(exc, re.IGNORECASE) if exc else None,
    )
    for rid, label, meaning, rtype, inc, exc in ROOT_RULES
]

ROOT_META: Dict[str, Dict[str, str]] = {
    rid: {"id": rid, "label": label, "meaning": meaning, "type": rtype}
    for rid, label, meaning, rtype, _, _ in ROOT_RULES
}
ROOT_META["core_misc"] = {
    "id": "core_misc",
    "label": "Core Vocab",
    "meaning": "คำศัพท์แกนกลางพื้นฐาน",
    "type": "misc",
}


def analyze_morphemes(word: str, primary_id: str, meaning_th: str = "") -> Tuple[str, List[Dict[str, str]]]:
    """ถอดโครงสร้างหน่วยคำละเอียด (Prefix + Root + Suffix + ตรรกะความหมาย)"""
    meta = ROOT_META[primary_id]
    morphemes: List[Dict[str, str]] = []
    text_parts: List[str] = []

    # ตรวจจับ Prefix
    found_pre = None
    for pre, pre_th in PREFIX_BREAKDOWN:
        if word.startswith(pre) and len(word) - len(pre) >= 3:
            found_pre = (pre, pre_th)
            break

    # ตรวจจับ Suffix
    found_suf = None
    for suf, suf_th in SUFFIX_BREAKDOWN:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            if found_pre and len(word) - len(found_pre[0]) - len(suf) < 2:
                continue
            found_suf = (suf, suf_th)
            break

    if meta["type"] == "root":
        if found_pre:
            morphemes.append({"part": f"{found_pre[0]}-", "role": "prefix", "meaning": found_pre[1]})
            text_parts.append(f"{found_pre[0]}- ({found_pre[1]})")
        morphemes.append({"part": meta["label"], "role": "root", "meaning": meta["meaning"]})
        text_parts.append(f"ราก {meta['label']} ({meta['meaning']})")
        if found_suf:
            morphemes.append({"part": f"-{found_suf[0]}", "role": "suffix", "meaning": found_suf[1]})
            text_parts.append(f"-{found_suf[0]} ({found_suf[1]})")
    elif meta["type"] == "affix":
        if primary_id.startswith("pre_") and found_pre:
            stem = word[len(found_pre[0]):]
            morphemes.append({"part": f"{found_pre[0]}-", "role": "prefix", "meaning": meta["meaning"]})
            morphemes.append({"part": stem, "role": "root", "meaning": "คำตั้งต้น (Stem)"})
            text_parts.append(f"อุปสรรค {found_pre[0]}- ({meta['meaning']}) + ฐานคำ {stem}")
            if found_suf and len(stem) > len(found_suf[0]) + 2:
                morphemes.append({"part": f"-{found_suf[0]}", "role": "suffix", "meaning": found_suf[1]})
                text_parts.append(f"-{found_suf[0]} ({found_suf[1]})")
        elif primary_id.startswith("suf_") and found_suf:
            stem = word[:-len(found_suf[0])]
            if found_pre and len(stem) > len(found_pre[0]) + 2:
                morphemes.append({"part": f"{found_pre[0]}-", "role": "prefix", "meaning": found_pre[1]})
                stem = stem[len(found_pre[0]):]
                text_parts.append(f"{found_pre[0]}- ({found_pre[1]})")
            morphemes.append({"part": stem, "role": "root", "meaning": "คำตั้งต้น (Stem)"})
            morphemes.append({"part": f"-{found_suf[0]}", "role": "suffix", "meaning": meta["meaning"]})
            text_parts.append(f"ฐานคำ {stem} + ปัจจัย -{found_suf[0]} ({meta['meaning']})")
        else:
            morphemes.append({"part": meta["label"], "role": "affix", "meaning": meta["meaning"]})
            text_parts.append(f"หน่วยคำ {meta['label']} ({meta['meaning']})")
    else:
        if found_pre:
            morphemes.append({"part": f"{found_pre[0]}-", "role": "prefix", "meaning": found_pre[1]})
            text_parts.append(f"{found_pre[0]}- ({found_pre[1]})")
        morphemes.append({"part": word, "role": "root", "meaning": "คำศัพท์แกนกลาง"})
        if found_suf:
            morphemes.append({"part": f"-{found_suf[0]}", "role": "suffix", "meaning": found_suf[1]})
            text_parts.append(f"-{found_suf[0]} ({found_suf[1]})")
        if not text_parts:
            text_parts.append(f"คำพื้นฐานแกนกลาง (Core Word) ไม่ผันจากรากละตินหลัก")

    if word in CURATED_ROOT_OVERRIDES:
        note = CURATED_ROOT_OVERRIDES[word][1]
    else:
        formula = " + ".join(text_parts)
        if meaning_th and has_thai(meaning_th):
            note = f'{formula} → ผสานความหมายสื่อถึง "{meaning_th}"'
        else:
            note = formula
    return note, morphemes


def build_etymology_note(word: str, primary_id: str) -> str:
    note, _ = analyze_morphemes(word, primary_id)
    return note


def classify_roots(word: str) -> Tuple[str, List[str], str]:
    """คืนค่า (primary_root_id, secondary_root_ids, etymology_note)"""
    matched_roots: List[str] = []
    matched_affixes: List[str] = []

    if word in CURATED_ROOT_OVERRIDES:
        matched_roots.append(CURATED_ROOT_OVERRIDES[word][0])

    for rid, _, _, rtype, inc_re, exc_re in COMPILED_RULES:
        if rid in matched_roots:
            continue
        if exc_re and exc_re.search(word):
            continue
        if inc_re.search(word):
            if rtype == "root":
                matched_roots.append(rid)
            else:
                matched_affixes.append(rid)

    if matched_roots:
        primary = matched_roots[0]
    elif matched_affixes:
        primary = matched_affixes[0]
    else:
        primary = "core_misc"

    secondary = [r for r in (matched_roots + matched_affixes) if r != primary]
    etymology = build_etymology_note(word, primary)
    return primary, secondary, etymology


# ======================================================================
# 5. ดึงข้อมูล IPA (UK/US), ตัวอย่างประโยค, POS และคำพ้องความหมาย (Synonyms)
# ======================================================================
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"})


def fetch_ipa_and_dict(word: str) -> Dict[str, Any]:
    """ดึง UK/US IPA, POS, ตัวอย่างประโยค และคำพ้องจาก Free Dictionary API"""
    url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}"
    ipa_uk, ipa_us, example, pos, definition = "", "", "", "", ""
    dict_syns: List[str] = []

    try:
        res = SESSION.get(url, timeout=8)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, list) and data:
                entry = data[0]
                fallback_ipa = entry.get("phonetic", "").strip()

                for ph in entry.get("phonetics", []):
                    text = ph.get("text", "").strip()
                    audio = ph.get("audio", "").lower()
                    if not text:
                        continue
                    if "-uk" in audio and not ipa_uk:
                        ipa_uk = text
                    elif "-us" in audio and not ipa_us:
                        ipa_us = text
                    elif not fallback_ipa:
                        fallback_ipa = text

                ipa_uk = ipa_uk or fallback_ipa
                ipa_us = ipa_us or fallback_ipa

                for meaning in entry.get("meanings", []):
                    if not pos and meaning.get("partOfSpeech"):
                        pos = normalize_pos(meaning["partOfSpeech"])
                    for s in meaning.get("synonyms", []):
                        s_clean = s.strip().lower()
                        if re.match(r"^[a-z]{2,20}$", s_clean) and s_clean != word:
                            dict_syns.append(s_clean)
                    for d in meaning.get("definitions", []):
                        if not definition and d.get("definition"):
                            definition = d["definition"].strip()
                        if not example and d.get("example"):
                            example = d["example"].strip()
                        for s in d.get("synonyms", []):
                            s_clean = s.strip().lower()
                            if re.match(r"^[a-z]{2,20}$", s_clean) and s_clean != word:
                                dict_syns.append(s_clean)
    except Exception:
        pass

    # Fallback IPA ออฟไลน์ด้วย eng_to_ipa
    if (not ipa_uk or not ipa_us) and ipa_fallback is not None:
        try:
            conv = ipa_fallback.convert(word)
            if conv and "*" not in conv:
                formatted = f"/{conv}/"
                ipa_us = ipa_us or formatted
                ipa_uk = ipa_uk or formatted
        except Exception:
            pass

    if not example:
        example = f"We often use the word {word} in daily English."

    return {
        "ipa_uk": ipa_uk or f"/{word}/",
        "ipa_us": ipa_us or f"/{word}/",
        "pos": pos,
        "definition": definition,
        "example": example,
        "dict_synonyms": list(dict.fromkeys(dict_syns))[:8],
    }


def fetch_datamuse_synonyms(word: str, max_syns: int = 5) -> List[Dict[str, Any]]:
    """ดึงคำพ้องความหมายพร้อมคะแนนความใกล้เคียงและความถี่คำจาก Datamuse API"""
    results: List[Dict[str, Any]] = []
    seen = {word}

    # เรียก rel_syn ก่อน (คำพ้องตรง) แล้วเสริมด้วย ml (means like)
    endpoints = [
        f"https://api.datamuse.com/words?rel_syn={word}&md=f,p&max={max_syns + 4}",
        f"https://api.datamuse.com/words?ml={word}&md=f,p&max={max_syns + 4}",
    ]

    for url in endpoints:
        if len(results) >= max_syns:
            break
        try:
            res = SESSION.get(url, timeout=6)
            if res.status_code != 200:
                continue
            for item in res.json():
                w = item.get("word", "").strip().lower()
                if not re.match(r"^[a-z]{2,20}$", w) or w in seen:
                    continue
                seen.add(w)

                freq = 0.0
                for tag in item.get("tags", []):
                    if tag.startswith("f:"):
                        try:
                            freq = float(tag[2:])
                        except ValueError:
                            pass

                results.append({
                    "word": w,
                    "score": item.get("score", 0),
                    "freq": freq,
                })
                if len(results) >= max_syns:
                    break
        except Exception:
            continue

    return results


def normalize_pos(raw_pos: str) -> str:
    mapping = {
        "noun": "n.", "verb": "v.", "adjective": "adj.",
        "adverb": "adv.", "preposition": "prep.", "conjunction": "conj.",
        "pronoun": "pron.", "interjection": "interj.", "determiner": "det.",
    }
    key = raw_pos.strip().lower().rstrip(".")
    return mapping.get(key, raw_pos.strip())


def compute_nuance(base_level: str, syn_level: str, syn_freq: float) -> str:
    """วิเคราะห์ความต่างของน้ำหนักคำ (Nuance) ระหว่างคำหลักกับคำพ้อง"""
    rank = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}
    diff = rank.get(syn_level, 3) - rank.get(base_level, 2)

    if diff >= 2 or (syn_freq > 0 and syn_freq < 3.0):
        return "ทางการ / ระดับสูงกว่า"
    if diff == 1 or (syn_freq > 0 and syn_freq < 12.0):
        return "เข้มข้น / เจาะจงกว่า"
    if diff <= -1 or syn_freq >= 60.0:
        return "ใช้ทั่วไป / ภาษาพูด"
    return "ความหมายใกล้เคียงมาก"


def enrich_single_word(word: str, max_syns: int) -> Tuple[str, Dict[str, Any]]:
    """ดึงข้อมูลทั้งหมดของคำศัพท์ 1 คำ"""
    d_info = fetch_ipa_and_dict(word)
    dm_syns = fetch_datamuse_synonyms(word, max_syns=max_syns)

    # รวมคำพ้องจาก Dictionary API + Datamuse โดยไม่ซ้ำ
    merged_syns: List[Dict[str, Any]] = []
    seen = {word}
    for s in dm_syns:
        seen.add(s["word"])
        merged_syns.append(s)
    for sw in d_info["dict_synonyms"]:
        if sw not in seen and len(merged_syns) < max_syns:
            seen.add(sw)
            merged_syns.append({"word": sw, "score": 500, "freq": 15.0})

    return word, {
        "ipa_uk": d_info["ipa_uk"],
        "ipa_us": d_info["ipa_us"],
        "pos": d_info["pos"],
        "definition": d_info["definition"],
        "example": d_info["example"],
        "raw_synonyms": merged_syns,
        "th": "",
        "example_th": "",
    }


THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")


def has_thai(text: Optional[str]) -> bool:
    """ตรวจสอบว่าข้อความมีอักษรภาษาไทยจริงหรือไม่"""
    return bool(text and THAI_CHAR_RE.search(str(text)))


class ThaiTranslatorManager:
    """ระบบแปลอังกฤษ -> ไทย แบบหลายเอนจิน (Edge API / Google GTX / Clients5 / MyMemory)
    ทดสอบการเชื่อมต่ออัตโนมัติก่อนเริ่ม และสลับเอนจินทันทีเมื่อโดนจำกัดความเร็ว (ไม่ค้าง)"""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "th,en-US;q=0.9,en;q=0.8",
        })
        self.edge_token: Optional[str] = None
        self.edge_token_time: float = 0.0
        self.active_engines: List[str] = []
        self.fail_counts: Counter = Counter()
        self.tested: bool = False

    def _get_edge_token(self, timeout: int = 6) -> Optional[str]:
        now = time.time()
        if self.edge_token and (now - self.edge_token_time) < 480:
            return self.edge_token
        res = self.session.get("https://edge.microsoft.com/translate/auth", timeout=timeout)
        if res.status_code == 200 and len(res.text.strip()) > 20:
            self.edge_token = res.text.strip()
            self.edge_token_time = now
            return self.edge_token
        raise RuntimeError(f"Edge auth HTTP {res.status_code}")

    def _batch_edge(self, texts: List[str], timeout: int = 12) -> Dict[str, str]:
        """Microsoft Edge Translator API: รับ JSON Array ได้ทีละ 40 รายการใน 1 Request"""
        token = self._get_edge_token(timeout=min(timeout, 6))
        url = "https://api-edge.cognitive.microsofttranslator.com/translate"
        params = {"from": "en", "to": "th", "api-version": "3.0"}
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        payload = [{"Text": t} for t in texts]
        res = self.session.post(url, params=params, headers=headers, json=payload, timeout=timeout)
        if res.status_code == 401:
            self.edge_token = None
            token = self._get_edge_token(timeout=6)
            headers["Authorization"] = f"Bearer {token}"
            res = self.session.post(url, params=params, headers=headers, json=payload, timeout=timeout)
        if res.status_code != 200:
            raise RuntimeError(f"HTTP {res.status_code}")
        data = res.json()
        out: Dict[str, str] = {}
        if isinstance(data, list) and len(data) == len(texts):
            for src, item in zip(texts, data):
                trs = item.get("translations", [])
                if trs:
                    val = str(trs[0].get("text", "")).strip()
                    if has_thai(val):
                        out[src] = val
        return out

    def _batch_google_gtx(self, texts: List[str], timeout: int = 10) -> Dict[str, str]:
        """Google Translate GTX (GET) พร้อมตัวเลขกำกับบรรทัด"""
        numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts))
        url = "https://translate.googleapis.com/translate_a/single"
        params = {"client": "gtx", "sl": "en", "tl": "th", "dt": "t", "q": numbered}
        res = self.session.get(url, params=params, timeout=timeout)
        if res.status_code != 200:
            raise RuntimeError(f"HTTP {res.status_code}")
        data = res.json()
        if not (isinstance(data, list) and data and isinstance(data[0], list)):
            raise RuntimeError("Invalid JSON")
        full = "".join(seg[0] for seg in data[0] if seg and seg[0])
        out: Dict[str, str] = {}
        for line in full.splitlines():
            m = re.match(r"^\s*\[(\d+)\]\s*(.+)$", line.strip())
            if m:
                idx = int(m.group(1))
                val = m.group(2).strip()
                if 0 <= idx < len(texts) and has_thai(val):
                    out[texts[idx]] = val
        # กรณีส่ง 1 คำตรงๆ แล้ว Google ตัด [0] ออก
        if len(texts) == 1 and not out:
            cleaned = re.sub(r"^\s*\[\d+\]\s*", "", full).strip()
            if has_thai(cleaned):
                out[texts[0]] = cleaned
        return out

    def _batch_google_clients5(self, texts: List[str], timeout: int = 10) -> Dict[str, str]:
        """Google clients5 dict-chrome-ex endpoint (ส่งได้หลาย q ใน 1 Request)"""
        url = "https://clients5.google.com/translate_a/t"
        params = [("client", "dict-chrome-ex"), ("sl", "en"), ("tl", "th")]
        for t in texts:
            params.append(("q", t))
        res = self.session.get(url, params=params, timeout=timeout)
        if res.status_code != 200:
            raise RuntimeError(f"HTTP {res.status_code}")
        data = res.json()
        out: Dict[str, str] = {}
        if isinstance(data, list):
            if len(texts) == 1 and data and isinstance(data[0], str):
                val = data[0].strip()
                if has_thai(val):
                    out[texts[0]] = val
            elif len(data) == len(texts):
                for src, item in zip(texts, data):
                    val = item[0] if isinstance(item, list) and item else item
                    val_s = str(val).strip()
                    if has_thai(val_s):
                        out[src] = val_s
        return out

    def _batch_mymemory(self, texts: List[str], timeout: int = 8) -> Dict[str, str]:
        """MyMemory Free Translation API (อิสระจาก Google/Microsoft)"""
        out: Dict[str, str] = {}
        for src in texts:
            res = self.session.get(
                "https://api.mymemory.translated.net/get",
                params={"q": src, "langpair": "en|th"},
                timeout=timeout,
            )
            if res.status_code != 200:
                raise RuntimeError(f"HTTP {res.status_code}")
            data = res.json()
            val = str(data.get("responseData", {}).get("translatedText", "")).strip()
            if has_thai(val) and "MYMEMORY WARNING" not in val.upper():
                out[src] = val
            time.sleep(0.15)
        return out

    def _call_engine(self, name: str, texts: List[str], timeout: int = 10) -> Dict[str, str]:
        if name == "edge":
            return self._batch_edge(texts, timeout=timeout)
        if name == "google_gtx":
            return self._batch_google_gtx(texts, timeout=timeout)
        if name == "google_clients5":
            return self._batch_google_clients5(texts, timeout=timeout)
        if name == "mymemory":
            return self._batch_mymemory(texts, timeout=timeout)
        return {}

    def probe_engines(self) -> List[str]:
        """ทดสอบทุกเอนจินแปลภาษาด้วยคำว่า 'station' เพื่อเลือกตัวที่เร็วและไม่โดนบล็อก"""
        if self.tested:
            return self.active_engines
        self.tested = True
        print("กำลังทดสอบเอนจินแปลภาษาไทยอัตโนมัติ...")
        candidates = ["edge", "google_gtx", "google_clients5", "mymemory"]
        for name in candidates:
            try:
                res = self._call_engine(name, ["station"], timeout=6)
                th = res.get("station", "")
                if has_thai(th):
                    print(f"  [OK]   {name:16s} : 'station' -> '{th}'")
                    self.active_engines.append(name)
                else:
                    print(f"  [FAIL] {name:16s} : ไม่ได้รับอักษรภาษาไทย")
            except Exception as exc:
                err_short = str(exc).splitlines()[0][:70]
                print(f"  [FAIL] {name:16s} : {err_short}")

        if self.active_engines:
            print(f"  => เลือกใช้เอนจินหลัก: {self.active_engines[0]} (สำรอง: {self.active_engines[1:]})")
        else:
            print("  [ERROR] ไม่สามารถเชื่อมต่อเอนจินแปลภาษาใดได้เลย (เช็กอินเทอร์เน็ต/Firewall)")
        return self.active_engines

    def translate_chunk(self, chunk: List[str]) -> Dict[str, str]:
        """แปล 1 ชุดโดยลองเอนจินที่ใช้งานได้ตามลำดับ และตัดเอนจินที่พังออกอัตโนมัติ"""
        if not self.active_engines:
            return {}

        for name in list(self.active_engines):
            try:
                # แบ่งขนาดย่อยให้เหมาะกับแต่ละเอนจิน
                sub_limit = 40 if name == "edge" else (18 if name.startswith("google") else 5)
                merged: Dict[str, str] = {}
                for j in range(0, len(chunk), sub_limit):
                    sub = chunk[j:j + sub_limit]
                    part = self._call_engine(name, sub, timeout=12)
                    merged.update(part)
                    if j + sub_limit < len(chunk):
                        time.sleep(0.15)
                if merged:
                    self.fail_counts[name] = 0
                    return merged
                raise RuntimeError("Empty result")
            except Exception:
                self.fail_counts[name] += 1
                if self.fail_counts[name] >= 3 and name in self.active_engines:
                    print(f"\n  [WARN] เอนจิน {name} ถูกจำกัดความเร็ว — สลับไปใช้เอนจินสำรองอัตโนมัติ")
                    self.active_engines.remove(name)
        return {}


TRANSLATOR_MGR = ThaiTranslatorManager()


def translate_batch_thai(
    texts: List[str],
    batch_size: int = 35,
    desc: str = "กำลังแปลภาษาไทย",
    on_batch_done: Any = None,
) -> Dict[str, str]:
    """แปลชุดข้อความอังกฤษ -> ไทย พร้อมเซฟแคชระหว่างทาง"""
    unique_texts = list(dict.fromkeys([t.strip() for t in texts if t and t.strip()]))
    output: Dict[str, str] = {}
    if not unique_texts:
        return output

    engines = TRANSLATOR_MGR.probe_engines()
    if not engines:
        return output

    # ปรับ batch_size อัตโนมัติตามเอนจินหลัก (Edge แปลได้ทีละ 40 คำ/ครั้ง เร็วมาก)
    eff_batch = 40 if engines[0] == "edge" else (20 if engines[0].startswith("google") else 8)
    eff_batch = min(batch_size, eff_batch) if batch_size < eff_batch else eff_batch

    ok_count = 0
    for b_idx, i in enumerate(tqdm(range(0, len(unique_texts), eff_batch), desc=desc)):
        if not TRANSLATOR_MGR.active_engines:
            print("\n  [WARN] เอนจินแปลภาษาทั้งหมดถูกจำกัดชั่วคราว — บันทึกส่วนที่แปลได้แล้วและดำเนินการต่อ")
            break
        chunk = unique_texts[i:i + eff_batch]
        batch_map = TRANSLATOR_MGR.translate_chunk(chunk)
        if batch_map:
            output.update(batch_map)
            ok_count += len(batch_map)
            if on_batch_done:
                on_batch_done(batch_map, b_idx)
        time.sleep(0.18)

    print(f"  -> {desc} สำเร็จ {ok_count:,} / {len(unique_texts):,} รายการ")
    return output


# ======================================================================
# 6. ประกอบร่างโครงสร้าง 4 ชั้น -> vocab_graph.json + vocab_analyzed.csv
# ======================================================================
def assemble_graph(
    df: pd.DataFrame,
    cache: Dict[str, Dict[str, Any]],
    max_syns: int = 5,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """สร้างโครงสร้าง JSON ครบทั้ง 4 ชั้น (รากศัพท์ -> วงโคจร -> คำศัพท์ -> ใยคำพ้อง)"""

    # รอบที่ 1: จัดกลุ่มรากศัพท์ทั้งหมดก่อน เพื่อให้รู้ว่าคำพ้องอยู่รากไหน (Cross-root Warp)
    word_to_root: Dict[str, str] = {}
    word_to_level: Dict[str, str] = {}
    word_classification: Dict[str, Tuple[str, List[str], str]] = {}

    for _, row in df.iterrows():
        w = row["word"]
        primary, secondary, etymology = classify_roots(w)
        word_to_root[w] = primary
        word_to_level[w] = row["cefr"]
        word_classification[w] = (primary, secondary, etymology)

    # รอบที่ 2: สร้างอ็อบเจกต์คำศัพท์พร้อมคำพ้องความหมาย + Nuance + Cross-root link
    grouped_words: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    edge_weights: Counter = Counter()
    flat_rows: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        w = row["word"]
        level = row["cefr"]
        info = cache.get(w, {})
        primary, secondary, etymology = word_classification[w]

        pos_final = row["pos"] or info.get("pos", "") or "n."
        ipa_uk = info.get("ipa_uk") or f"/{w}/"
        ipa_us = info.get("ipa_us") or ipa_uk
        meaning_th = info.get("th") or info.get("definition", "")
        example = info.get("example") or f"This sentence uses the word {w}."
        example_th = info.get("example_th") or ""

        # สร้างรายการคำพ้อง (ชั้นที่ 3 & 4)
        synonyms_out: List[Dict[str, Any]] = []
        for s_item in info.get("raw_synonyms", [])[:max_syns]:
            sw = s_item["word"]
            s_info = cache.get(sw, {})
            s_root = word_to_root.get(sw)
            s_level = word_to_level.get(sw) or estimate_cefr(sw)
            s_ipa_uk = s_info.get("ipa_uk") or (
                f"/{ipa_fallback.convert(sw)}/"
                if ipa_fallback and "*" not in ipa_fallback.convert(sw)
                else f"/{sw}/"
            )
            s_ipa_us = s_info.get("ipa_us") or s_ipa_uk
            s_th = s_info.get("th", "")
            nuance = compute_nuance(level, s_level, s_item.get("freq", 0.0))

            syn_obj: Dict[str, Any] = {
                "word": sw,
                "level": s_level,
                "ipa_uk": s_ipa_uk,
                "ipa_us": s_ipa_us,
                "meaning_th": s_th,
                "nuance": nuance,
                "in_dataset": sw in word_to_root,
            }
            if s_root and s_root != primary:
                syn_obj["root_id"] = s_root
                syn_obj["root_label"] = ROOT_META[s_root]["label"]
                # เพิ่มน้ำหนักเส้นใยระหว่างรากที่เชื่อมกันผ่านคำพ้องด้วย
                pair = tuple(sorted([primary, s_root]))
                edge_weights[pair] += 1
            synonyms_out.append(syn_obj)

        etymology_rich, morphemes = analyze_morphemes(w, primary, meaning_th)
        etymology = etymology_rich

        word_obj = {
            "word": w,
            "pos": pos_final,
            "level": level,
            "ipa_uk": ipa_uk,
            "ipa_us": ipa_us,
            "meaning_th": meaning_th,
            "definition_en": info.get("definition", ""),
            "example": example,
            "example_th": example_th,
            "etymology": etymology,
            "morphemes": morphemes,
            "synonyms": synonyms_out,
        }
        grouped_words[primary].append(word_obj)

        # เส้นใยจากหน่วยคำร่วมกัน (เช่น รากหลัก + Suffix)
        for sec in secondary:
            pair = tuple(sorted([primary, sec]))
            edge_weights[pair] += 2

        flat_rows.append({
            "word": w,
            "pos": pos_final,
            "level": level,
            "root_id": primary,
            "root_label": ROOT_META[primary]["label"],
            "root_meaning": ROOT_META[primary]["meaning"],
            "ipa_uk": ipa_uk,
            "ipa_us": ipa_us,
            "meaning_th": meaning_th,
            "etymology": etymology,
            "synonyms": ", ".join(s["word"] for s in synonyms_out),
            "example": example,
            "example_th": example_th,
        })

    # รอบที่ 3: จัดกลุ่มรากศัพท์และคำนวณสถิติสัดส่วน A1-B2
    level_rank = {"A1": 0, "A2": 1, "B1": 2, "B2": 3}
    roots_output: List[Dict[str, Any]] = []

    for rid, words_list in grouped_words.items():
        # ถ้ารากมีคำน้อยมาก (< 2 คำ) และไม่ใช่รากหลัก ให้ยุบเข้า core_misc ได้ตามต้องการ
        # แต่เก็บไว้เพื่อให้เห็นรากครบถ้วนและแม่นยำที่สุด
        counts = Counter(w["level"] for w in words_list)
        total = len(words_list)
        words_sorted = sorted(words_list, key=lambda x: (level_rank.get(x["level"], 2), x["word"]))

        roots_output.append({
            "id": rid,
            "label": ROOT_META[rid]["label"],
            "meaning": ROOT_META[rid]["meaning"],
            "type": ROOT_META[rid]["type"],
            "total": total,
            "stats": {
                "A1": counts["A1"],
                "A2": counts["A2"],
                "B1": counts["B1"],
                "B2": counts["B2"],
            },
            "b2_ratio": round(counts["B2"] / total, 4) if total else 0.0,
            "words": words_sorted,
        })

    # เรียงอันดับจากรากที่มีคำระดับ B2 มากที่สุด
    roots_output.sort(key=lambda r: (r["stats"]["B2"], r["total"]), reverse=True)

    valid_ids = {r["id"] for r in roots_output}
    edges_output = [
        {"source": u, "target": v, "weight": w}
        for (u, v), w in edge_weights.items()
        if u in valid_ids and v in valid_ids and w >= 1
    ]
    # คัดเส้นใยสูงสุดไม่เกิน 600 เส้นเพื่อความลื่นไหล 60fps บนหน้าเว็บ
    edges_output.sort(key=lambda e: e["weight"], reverse=True)
    edges_output = edges_output[:600]

    total_syns = sum(len(w["synonyms"]) for r in roots_output for w in r["words"])
    graph_data = {
        "meta": {
            "version": "2.0",
            "source": "Oxford 3000 / CEFR",
            "total_words": len(flat_rows),
            "total_roots": len(roots_output),
            "total_edges": len(edges_output),
            "total_synonym_links": total_syns,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "roots": roots_output,
        "edges": edges_output,
    }
    return graph_data, pd.DataFrame(flat_rows)


# ======================================================================
# 7. ตัวรันหลัก (CLI Pipeline)
# ======================================================================
def save_cache(cache_path: str, cache: Dict[str, Any]) -> None:
    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


def run_pipeline(args: argparse.Namespace) -> None:
    df = load_wordlist(args.input, args.limit)
    print(f"พร้อมประมวลผลคำศัพท์ทั้งหมด: {len(df)} คำ (รองรับกฎรากศัพท์ {len(ROOT_RULES)} ราก)")

    cache: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(args.cache):
        with open(args.cache, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"โหลดแคชเดิมสำเร็จ: {len(cache)} คำ")

    # ขั้นที่ 1: ดึง IPA + ประโยค + คำพ้องความหมายแบบคู่ขนาน (Multi-thread)
    if not args.rebuild_only:
        missing_words = [w for w in df["word"] if w not in cache]
        if missing_words:
            print(f"กำลังดึง IPA, ตัวอย่างประโยค และคำพ้องสำหรับ {len(missing_words)} คำ...")
            completed_count = 0
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                future_map = {
                    executor.submit(enrich_single_word, w, args.max_synonyms): w
                    for w in missing_words
                }
                for future in tqdm(as_completed(future_map), total=len(missing_words), desc="ดึงข้อมูลคำศัพท์"):
                    w_res, data_res = future.result()
                    cache[w_res] = data_res
                    completed_count += 1
                    if completed_count % 30 == 0:
                        save_cache(args.cache, cache)
            save_cache(args.cache, cache)

        # ขั้นที่ 2: แปลภาษาไทยแบบเรียงลำดับความสำคัญ (คำศัพท์หลัก -> ประโยคตัวอย่าง -> คำพ้องภายนอก)
        # หากกด Ctrl+C ระหว่างทาง จะเซฟแคชที่แปลได้ทั้งหมดและสร้างไฟล์ JSON/CSV ให้ทันที
        if not args.no_translate:
            try:
                # 2.1 แปลคำศัพท์หลัก (3,665 คำ) ก่อนเสมอ
                main_words_need_th = [w for w in df["word"] if not has_thai(cache.get(w, {}).get("th", ""))]
                if main_words_need_th:
                    print(f"\n[1/3] คำศัพท์หลักที่ต้องแปลภาษาไทย: {len(main_words_need_th):,} คำ")

                    def save_main_batch(bmap: Dict[str, str], b_idx: int) -> None:
                        for wk, thv in bmap.items():
                            cache.setdefault(wk, {})["th"] = thv
                        if (b_idx + 1) % 5 == 0:
                            save_cache(args.cache, cache)

                    tr_main = translate_batch_thai(
                        main_words_need_th,
                        batch_size=40,
                        desc="แปลคำศัพท์หลัก (ไทย)",
                        on_batch_done=save_main_batch,
                    )
                    for wk, thv in tr_main.items():
                        cache.setdefault(wk, {})["th"] = thv
                    save_cache(args.cache, cache)

                # 2.2 แปลประโยคตัวอย่างของคำศัพท์หลัก
                ex_to_words: Dict[str, List[str]] = defaultdict(list)
                for w in df["word"]:
                    ex_t = cache.get(w, {}).get("example", "")
                    if ex_t and not has_thai(cache[w].get("example_th", "")):
                        ex_to_words[ex_t].append(w)

                ex_need_th = list(ex_to_words.keys())
                if ex_need_th and TRANSLATOR_MGR.active_engines:
                    print(f"\n[2/3] ประโยคตัวอย่างที่ต้องแปลภาษาไทย: {len(ex_need_th):,} ประโยค")

                    def save_ex_batch(bmap: Dict[str, str], b_idx: int) -> None:
                        for ext, thv in bmap.items():
                            for wk in ex_to_words.get(ext, []):
                                cache[wk]["example_th"] = thv
                        if (b_idx + 1) % 5 == 0:
                            save_cache(args.cache, cache)

                    tr_ex = translate_batch_thai(
                        ex_need_th,
                        batch_size=20,
                        desc="แปลประโยคตัวอย่าง (ไทย)",
                        on_batch_done=save_ex_batch,
                    )
                    for ext, thv in tr_ex.items():
                        for wk in ex_to_words.get(ext, []):
                            cache[wk]["example_th"] = thv
                    save_cache(args.cache, cache)

                # 2.3 แปลคำพ้องภายนอก (นอกเหนือจากชุดคำศัพท์หลัก)
                if not args.skip_extra_synonyms and TRANSLATOR_MGR.active_engines:
                    syn_need_th: List[str] = []
                    for w in df["word"]:
                        for s in cache.get(w, {}).get("raw_synonyms", [])[:args.max_synonyms]:
                            sw = s["word"]
                            if not has_thai(cache.get(sw, {}).get("th", "")):
                                syn_need_th.append(sw)
                    syn_need_th = list(dict.fromkeys(syn_need_th))
                    if syn_need_th:
                        print(f"\n[3/3] คำพ้องภายนอกที่ต้องแปลภาษาไทย: {len(syn_need_th):,} คำ (กด Ctrl+C ได้ทุกเมื่อ ระบบจะเซฟที่แปลแล้วให้)")

                        def save_syn_batch(bmap: Dict[str, str], b_idx: int) -> None:
                            for wk, thv in bmap.items():
                                cache.setdefault(wk, {})["th"] = thv
                            if (b_idx + 1) % 5 == 0:
                                save_cache(args.cache, cache)

                        tr_syn = translate_batch_thai(
                            syn_need_th,
                            batch_size=40,
                            desc="แปลคำพ้องภายนอก (ไทย)",
                            on_batch_done=save_syn_batch,
                        )
                        for wk, thv in tr_syn.items():
                            cache.setdefault(wk, {})["th"] = thv
                        save_cache(args.cache, cache)
            except KeyboardInterrupt:
                print("\n[INFO] หยุดการแปลชั่วคราวตามคำสั่ง — กำลังบันทึกแคชและสร้างไฟล์ JSON/CSV จากข้อมูลที่มี...")
                save_cache(args.cache, cache)

    # ขั้นที่ 3: ประกอบร่าง JSON และส่งออก CSV
    graph_data, flat_df = assemble_graph(df, cache, max_syns=args.max_synonyms)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(graph_data, f, ensure_ascii=False, indent=2)
        else:
            json.dump(graph_data, f, ensure_ascii=False, separators=(",", ":"))

    flat_df.to_csv(args.csv_output, index=False, encoding="utf-8-sig")

    meta = graph_data["meta"]
    print("\n" + "=" * 60)
    print("สร้างจักรวาลคำศัพท์เสร็จสมบูรณ์!")
    print(f"  - ไฟล์สำหรับนำเข้าหน้าเว็บ : {args.output}")
    print(f"  - ไฟล์ตารางสำหรับ Excel   : {args.csv_output}")
    print(f"  - จำนวนคำศัพท์ทั้งหมด     : {meta['total_words']:,} คำ")
    print(f"  - จำนวนรากศัพท์ที่จัดกลุ่ม : {meta['total_roots']:,} ราก")
    print(f"  - จำนวนเส้นใยเชื่อมราก    : {meta['total_edges']:,} เส้น")
    print(f"  - จำนวนใยคำพ้องความหมาย  : {meta['total_synonym_links']:,} เส้น")
    print("=" * 60)
    print("ขั้นตอนถัดไป: รัน python -m http.server 8000 ที่โฟลเดอร์หลัก แล้วเปิด http://localhost:8000")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ดึงและวิเคราะห์คำศัพท์ภาษาอังกฤษ (Oxford 3000 + IPA + 150 ราก + คำพ้อง) สำหรับหน้าเว็บ Vocab Universe"
    )
    parser.add_argument("--input", type=str, default=None, help="พาธไฟล์ CSV หรือ TXT คำศัพท์ต้นทาง (ไม่ระบุ = ดาวน์โหลด Oxford 3000 อัตโนมัติ)")
    parser.add_argument("--output", type=str, default="vocab_graph.json", help="ชื่อไฟล์ JSON ปลายทาง (ค่าเริ่มต้น: vocab_graph.json)")
    parser.add_argument("--csv-output", type=str, default="vocab_analyzed.csv", help="ชื่อไฟล์ CSV สรุปตาราง (ค่าเริ่มต้น: vocab_analyzed.csv)")
    parser.add_argument("--cache", type=str, default="cache_vocab_enrichment.json", help="ไฟล์แคชสำหรับกันงานหาย")
    parser.add_argument("--limit", type=int, default=150, help="จำนวนคำที่ต้องการรัน (ตั้งเป็น 0 เพื่อรันครบทั้งหมด 3,000 คำ)")
    parser.add_argument("--max-synonyms", type=int, default=5, help="จำนวนคำพ้องสูงสุดต่อ 1 คำศัพท์ (ค่าเริ่มต้น: 5)")
    parser.add_argument("--workers", type=int, default=4, help="จำนวนเธรดดึง API พร้อมกัน (แนะนำ 3-5 เพื่อไม่ให้โดนบล็อก)")
    parser.add_argument("--no-translate", action="store_true", help="ข้ามการแปลภาษาไทย (รันไวมากสำหรับทดสอบโครงสร้าง)")
    parser.add_argument("--skip-extra-synonyms", action="store_true", help="แปลเฉพาะคำศัพท์หลัก 3,665 คำ + ประโยคตัวอย่าง (ข้ามคำพ้องภายนอก ~8,000 คำเพื่อให้เสร็จไวมาก)")
    parser.add_argument("--rebuild-only", action="store_true", help="สร้าง JSON ใหม่จากแคชเดิมทันทีโดยไม่เรียก API")
    parser.add_argument("--pretty", action="store_true", help="จัดย่อหน้า JSON ให้อ่านง่าย (ค่าเริ่มต้นจะบีบอัดให้เว็บโหลดไว)")
    return parser.parse_args()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_pipeline(parse_args())