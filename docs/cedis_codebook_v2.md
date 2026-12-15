# CEDIS mapping cedis_v2_2026-12-07e

Matching: each encounter's chief complaint (after abbreviation expansion), lower case, word boundaries, a plural s/es allowed. A term preceded in the same clause (clauses split at , ; .) by no, not, non, denies, denied, without, w/o, negative or neg is ignored. A term lying inside a longer matched term is ignored. Precedence among the remaining terms: the priority markers in the order listed, then the categories in the order listed (the order of the original pipeline). Terms in brackets were added in the revision: spelling and abbreviation variants of the term they follow, which they replace in category and precedence; no new clinical concept was added. If no term matches, the encounter takes its BERTopic topic's label: the frequency-weighted plurality of the members' own labels when it covers more than 50% of the topic; HDBSCAN noise has no topic label. ENT/Eye, Constitutional, Transfer/Admin and Abnormal test result are mapped but not analysed; a complaint whose only dictionary terms were negated does not take a topic label.

## Priority markers (in order)

- chest pain [c/p] -> Cardiac
- chest pressure -> Cardiac
- shortness of breath -> Respiratory
- shortness breath -> Respiratory
- breath shortness -> Respiratory
- dyspnea -> Respiratory
- suicidal ideation -> Psychiatric/MH
- homicidal ideation -> Psychiatric/MH
- abdominal pain -> GI/Abdominal
- abd pain [abdo pain] -> GI/Abdominal
- back pain -> Musculoskeletal
- headache -> Neurological
- seizure -> Neurological
- stroke -> Neurological
- syncope -> Neurological
- dizziness [dizzyness] -> Neurological
- altered mental status [altered ms, ms changes, mental status changes] -> Neurological
- subdural hematoma -> Neurological
- fall -> Trauma/Injury
- motor vehicle accident [motor vehicle collision] -> Trauma/Injury
- gastrointestinal bleeding [gastrointestinal bleed] -> GI/Abdominal
- vaginal bleeding [vag bleeding] -> Genitourinary
- flank pain -> Genitourinary
- hematuria -> Genitourinary
- urinary tract infection -> Genitourinary
- hyperglycemia -> Endocrine/Metabolic
- hypoglycemia -> Endocrine/Metabolic
- diabetic ketoacidosis -> Endocrine/Metabolic
- anemia -> Hematology/Oncology
- alcohol intoxication -> Substance/Tox
- drug overdose -> Substance/Tox
- fever -> Infectious
- rash -> Dermatological
- allergic reaction [allergic rxn] -> Dermatological

## Categories (in order)

- **Psychiatric/MH**: suicidal ideation, suicidal, homicidal ideation, homicidal, psychosis, psychotic, depression, depressive, hallucination, hallucinating, panic attack, anxiety, psychiatric [psych], mental health crisis
- **Substance/Tox**: alcohol intoxication, alcohol, etoh, drug overdose, overdose, toxic ingestion, intoxication, withdrawal
- **Endocrine/Metabolic**: hyperglycemia, hypoglycemia, diabetic ketoacidosis, dka, dehydration, electrolyte, thyroid, adrenal
- **Hematology/Oncology**: anemia, anaemia, coagulation, transfusion, thrombosis, chemotherapy, chemo, neutropenic
- **Cardiac**: chest pain [c/p], chest pressure, chest tightness, chest discomfort, palpitation, palpitations [palpatations], cardiac arrest, cardiac, angina, myocardial, atrial fibrillation, afib, arrhythmia, bradycardia, tachycardia, tachy, heart failure, chf
- **Respiratory**: shortness of breath, shortness breath, breath shortness, breathing, breathe, dyspnea, sob, cough, wheezing, asthma, pneumonia, chronic obstructive pulmonary disease, copd, respiratory distress [resp distress], hypoxia, hypoxemia, hemoptysis
- **Neurological**: headache, migraine, seizure, stroke, stroke symptoms, cva [cerebrovascular accident], subarachnoid hemorrhage, sah, subdural hematoma, sdh, transient ischemic attack, tia, dizziness [dizzyness], vertigo, dizzy, lightheaded [lightheadedness], altered mental status [altered ms, ms changes, mental status changes], ams, confusion, loss of consciousness, loc, syncope, presyncope, weakness, numbness, facial droop, slurred speech
- **Trauma/Injury**: fall, motor vehicle accident [motor vehicle collision], mvc, mva, pedestrian struck [ped struck], laceration, wound evaluation, fracture, fx, head injury, trauma, assault, contusion, sprain, burn, burns, bite
- **GI/Abdominal**: abdominal pain, abd pain [abdo pain], nausea vomiting, nausea, vomiting, diarrhea, constipation, rectal, bowel, right lower quadrant, left lower quadrant, right upper quadrant, left upper quadrant, epigastric pain, epigastric, gastrointestinal bleeding [gastrointestinal bleed], gi bleed, jaundice, hepatic, gallbladder, ercp
- **Genitourinary**: flank pain, flank, hematuria, urinary tract infection, uti, urinary retention, vaginal bleeding [vag bleeding], vaginal, pelvic pain, pelvic, testicular, kidney, bladder, dysuria
- **Infectious**: fever, sepsis, influenza like illness, ili, skin infection, cellulitis, abscess [abcess], myalgia
- **Musculoskeletal**: back pain, low back pain, lbp, neck pain, knee pain, shoulder pain, hip pain, leg pain, arm pain, foot pain, hand pain, wrist pain, ankle pain, rib pain, elbow pain, joint pain, lower extremity pain, upper extremity pain, musculoskeletal
- **ENT/Eye**: eye pain, visual changes [vision changes], vision loss, ear pain, hearing, sore throat, throat, nosebleed, epistaxis, dental, tooth pain, toothache, sinus pain, sinusitis
- **Dermatological**: rash, allergic reaction [allergic rxn], anaphylaxis, hives, pruritus, itching, ulcer
- **Constitutional**: fatigue, malaise, weakness generalized [generalized weakness, general weakness], failure to thrive, weight loss, unresponsive, lethargy
- **Transfer/Admin**: transfer, medication refill, follow up, referral, catheter, tube, foley
- **Abnormal test result**: abnormal laboratory result, abnormal labs [abnl labs, abnormal lab values]

## Trauma-mechanism rule (Musculoskeletal vs Trauma/Injury only)

If precedence gives Musculoskeletal and the complaint also names a current injury mechanism (assault, fall, motor vehicle accident, motor vehicle collision, mva, mvc, ped struck, pedestrian struck) that is not negated and not preceded in its clause by history of, h/o, hx, prior or previous, the encounter is Trauma/Injury. No other category is affected.

## Moved in v2

- abnormal laboratory result []: from Hematology/Oncology to Abnormal test result (not analysed)
- abnormal labs [abnl labs, abnormal lab values]: from Hematology/Oncology to Abnormal test result (not analysed)

## Not added (different clinical concepts)

brbpr, melena, hematemesis, coffee ground emesis, stemi, nstemi, hyperkalemia, hyponatremia, passed out, altered level of consciousness, blurred vision
