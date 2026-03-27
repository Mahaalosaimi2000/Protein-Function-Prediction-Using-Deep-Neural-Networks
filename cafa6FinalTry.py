import random
from Bio import SeqIO
import torch
import numpy as np
import pandas as pd
import pathlib
import torch
from esm import FastaBatchedDataset, pretrained
import os
from sklearn.preprocessing import OneHotEncoder
from Bio.SeqIO import write
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score



#قللنا حجم السلاسل الامينية للبروتين 
# حذفنا السلاسل القصيرة جدا لانها غير مفيدة ولا تحتوي على معلومات كافية 

MIN_length = 100
# حذفنا السلاسل الطويلة جدا لانها تسبب مشاكل في الذاكرة اثناء الترميز
MAX_length = 1000

# Filter train_sequences.fasta
train_sequences = "train_sequences.fasta"
test_sequences = "testsuperset.fasta"
filtered_sequences_train = "train_sequences.filtered.fasta"
filtered_sequences_test = "testsuperset.filtered.fasta"

# Count before filtering
train_total = sum(1 for _ in SeqIO.parse(train_sequences, "fasta"))
test_total = sum(1 for _ in SeqIO.parse(test_sequences, "fasta"))
print(f"train_sequences.fasta before filtering: {train_total}")
print(f"testsuperset.fasta before filtering: {test_total}")

train_count = 0
testsuperset_count = 0

with open(filtered_sequences_train, "w") as train_fasta:
    for record in SeqIO.parse(train_sequences, "fasta"):
        seq_length = len(record.seq)
        if MIN_length <= seq_length <= MAX_length:
            SeqIO.write(record, train_fasta, "fasta")
            train_count += 1

with open(filtered_sequences_test, "w") as testsuperset_fasta:
    for record in SeqIO.parse(test_sequences, "fasta"):
        seq_length = len(record.seq)
        if MIN_length <= seq_length <= MAX_length:
            SeqIO.write(record, testsuperset_fasta, "fasta")
            testsuperset_count += 1

print(f"Filtered sequences have been written to '{filtered_sequences_train}' and '{filtered_sequences_test}'.")
print(f"Sequences after filtering: {filtered_sequences_train} = {train_count}, {filtered_sequences_test} = {testsuperset_count}")
# ازالة السلاسل التي تحتوي على رموز غير معروفة (مثل X, B, Z, J, U, O)


# الرموز القياسية للأحماض الأمينية
standard_aas = set("ACDEFGHIKLMNPQRSTVWY")

input_fasta = "train_sequences.sorted.fasta"
output_fasta = "train_sequences.filtered_standard.fasta"

kept = 0
with open(output_fasta, "w") as out_test:
    for record in SeqIO.parse(input_fasta, "fasta"):
        seq = str(record.seq)
        if set(seq).issubset(standard_aas):
            SeqIO.write(record, out_test, "fasta")
            kept += 1
print(f"Filtered train sequences with standard amino acids have been written to '{output_fasta}'.")
print(f"sequnces filtered to standard amino acids: {kept}")


kept2 = 0
input_fasta2 = "testsuperset.sorted.fasta"
output_fasta2 = "testsuperset.filtered_standard.fasta"
with open(output_fasta2, "w") as out_test2:
    for record in SeqIO.parse(input_fasta2, "fasta"):
        seq = str(record.seq)
        if set(seq).issubset(standard_aas):
            SeqIO.write(record, out_test2, "fasta")
            kept2 += 1
print(f"Filtered Test sequences with standard amino acids have been written to '{output_fasta2}'.")
print(f"sequnces filtered to standard amino acids: {kept2}")
# إزالة التكرارات في ملفات الفاستا
seen = set()
with open("train_sequences.unique.fasta", "w") as unique_fasta:
    for record in SeqIO.parse(filtered_sequences_train, "fasta"):
        if str(record.seq) not in seen:
            SeqIO.write(record, unique_fasta, "fasta")
            seen.add(str(record.seq))
print(f"Unique sequences have been written to 'train_sequences.unique.fasta'. Total unique: {len(seen)}")

seen2 = set()
with open("testsuperset.unique.fasta", "w") as unique_fasta:
    for record in SeqIO.parse(filtered_sequences_test, "fasta"):
        if str(record.seq) not in seen2:
            SeqIO.write(record, unique_fasta, "fasta")
            seen2.add(str(record.seq))
print(f"Unique sequences have been written to 'testsuperset.unique.fasta'. Total unique: {len(seen2)}")

# ترتيب السلاسل الامينية على حسب الطول 
record = list(SeqIO.parse("train_sequences.unique.fasta", "fasta"))
record.sort(key=lambda x: len(x.seq))
with open("train_sequences.sorted.fasta", "w") as sorted_fasta:
    SeqIO.write(record, sorted_fasta, "fasta")
print("Sorted train sequences have been written to 'train_sequences.sorted.fasta'.")

# ترتيب سلاسل الاختبار على حسب الطول
record2 = list(SeqIO.parse("testsuperset.unique.fasta", "fasta"))
record2.sort(key=lambda x: len(x.seq))
with open("testsuperset.sorted.fasta", "w") as sorted_fasta:
    SeqIO.write(record2, sorted_fasta, "fasta")
print("Sorted test sequences have been written to 'testsuperset.sorted.fasta'.")



# ربط معرف التاكسون مع ملف الفاستا 
# 1. بناء mapping من ملف التاكسونومي
mapping = {}
with open("train_taxonomy.tsv") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) == 2:
            mapping[parts[0]] = parts[1]

# 2. أخذ عينة من بيانات التدريب
input_fasta = "train_sequences.sorted.fasta"
sample_size = 40000

record_test = list(SeqIO.parse(input_fasta, "fasta"))
sampled_test_record = random.sample(record_test, min(sample_size, len(record_test)))

# 3. كتابة ملف custom fasta للعينة فقط
output_fasta = "train_sequences.custom_sample.fasta"
with open(output_fasta, "w") as out_test:
    for record in sampled_test_record:
        acc = record.id.split("|")[1] if "|" in record.id else record.id
        taxon_id = mapping.get(acc, "NA")
        out_test.write(f">{acc}\t{taxon_id}\n{str(record.seq)}\n")
print(f"Custom sample fasta ({len(sampled_test_record)}) has been written to '{output_fasta}'.")

# اخذ عينات من بيانات الاختبار

input_fasta = "testsuperset.sorted.fasta"  # اسم ملف الاختبار
output_fasta = "testsuperset.sample.fasta"  # اسم ملف العينة الناتج
sample_size = 5000  # عدد العينات المطلوبة)

# قراءة كل السلاسل في قائمة
record_test = list(SeqIO.parse(input_fasta, "fasta"))

# أخذ عينة عشوائية بدون تكرار
sampled_test_record = random.sample(record_test, min(sample_size, len(record_test)))

# حفظ العينة في ملف جديد
with open(output_fasta, "w") as out_test:
    SeqIO.write(sampled_test_record, out_test, "fasta")
print("Sampled test sequences have been written to:", output_fasta)
print("Sampled test sequences count:", len(sampled_test_record))
def embedding_complete(fasta_file,output_dir):
    expected_id= set()
    with open(fasta_file) as f:
        for line in f:
            if line.startswith('>'):
                expected_id.add(line[1:].strip().split()[0])
    existing_id = {p.stem for p in output_dir.glob("*.pt")}
    to_process = expected_id - existing_id
    return len(to_process) == 0,to_process
# embedding extraction function
def extract_embeddings(model_name, fasta_file, output_dir, tokens_per_batch=4096, seq_length=1022,repr_layers=[12]):
    output_dir.mkdir(parents=True, exist_ok=True)
    done,to_process= embedding_complete(fasta_file,output_dir)
    if done:
        print(f"All embeddings already extracted in {output_dir}. Skipping extraction.")
        return
    else:
        print(f"Embeddings to_process for {len(to_process)} sequences. Extracting embeddings...")
        model, alphabet = pretrained.load_model_and_alphabet(model_name)
        model.eval()

        if torch.cuda.is_available():
            model = model.cuda()
        
        dataset = FastaBatchedDataset.from_file(fasta_file)
        batches = dataset.get_batch_indices(tokens_per_batch, extra_toks_per_seq=1)

        data_loader = torch.utils.data.DataLoader(
            dataset, 
            collate_fn=alphabet.get_batch_converter(seq_length), 
            batch_sampler=batches
        )

    #output_dir.mkdir(parents=True, exist_ok=True)
    
        with torch.no_grad():
            for batch_idx, (labels, strs, toks) in enumerate(data_loader):
        # تحقق إذا في أي ملف ناقص في هذا الباتش
                to_process = []
                for i, label in enumerate(labels):
                    entry_id = label.split()[0]
                    filename = output_dir / f"{entry_id}.pt"
                    if not (output_dir/ f"{entry_id}.pt").exists():
                        to_process.append(i)
                if not to_process:
                    continue  # كل الملفات في هذا الباتش موجودة، تجاوز الباتش بالكامل

                print(f'Processing batch {batch_idx + 1} / {len(batches)} (missing: {len(to_process)})')

                if torch.cuda.is_available():
                    #toks = toks.to(device="cuda", non_blocking=True)
                    toks = toks.cuda(non_blocking=True)

                out = model(toks, repr_layers=repr_layers, return_contacts=False)
                # logits = out["logits"].to(device="cpu")
                # representations = {layer: t.to(device="cpu") for layer, t in out["representations"].items()}
                reps = {k: v.cpu() for k, v in out["representations"].items()}
                for i in to_process:
                    entry_id = labels[i].split()[0]
                    # filename = output_dir / f"{entry_id}.pt"
                    truncate_len = min(seq_length, len(strs[i]))
                    torch.save({
                        "entry_id": entry_id,
                        "mean_representations": {
                            layer: reps[layer][i, 1 : truncate_len + 1].mean(0).clone()
                            for layer in reps 
                        }
                    }, output_dir / f"{entry_id}.pt")

                # df_taxonID_entryID = {"entry_id": entry_id}
                # df_taxonID_entryID["mean_representations"] = {
                #     layer: t[i, 1 : truncate_len + 1].mean(0).clone()
                #     for layer, t in representations.items()
                # }
                # torch.save(df_taxonID_entryID, filename)

model_name = 'esm2_t12_35M_UR50D'
fasta_file = "train_sequences.custom_sample.fasta"
output_dir  = pathlib.Path('train_embeddings')

print("Note: The existing embeddings in the folder were generated by a previous run of this script (not downloaded from Google or any external source).")
user_input = input("Do you want to re-extract sequence embeddings instead of using the existing ones? it may take 4 hours (yes/no): ").strip().lower()
if user_input == "yes":
    extract_embeddings(model_name, fasta_file, output_dir)
    model_name = 'esm2_t12_35M_UR50D'
    fasta_file = "testsuperset.sample.fasta"
    output_dir = pathlib.Path('test_embeddings')
    extract_embeddings(model_name, fasta_file, output_dir)
    print("Embeddings extraction completed and saved.")
else:
    print("Using the embeddings generated previously by this script. Skipping extraction step.")
    model_name = 'esm2_t12_35M_UR50D'
    fasta_file = "testsuperset.sample.fasta"
    output_dir = pathlib.Path('test_embeddings')
# ========================
print("\nPreparing training and test dataframes...")
# دمج جميع ملفات التدريب في DataFrame واحد
# تحميل التضمينات من مجلد embeddings
emb_dir = "train_embeddings"  
# أو test_embeddings
embeddings = []
ids = []

for fname in os.listdir(emb_dir):
    if fname.endswith(".pt"):
        data = torch.load(os.path.join(emb_dir, fname))
        ids.append(data["entry_id"])
        emb = data["mean_representations"][12].numpy()  # غيّر 12 للطبقة التي استخدمتها
        embeddings.append(emb)

# تحويلهم إلى DataFrame
emb_df = pd.DataFrame(embeddings)
emb_df["EntryID"] = ids
print("Merge embeddings sequences with taxon_id for training data...")
# ربط التضمين مع taxon_id
taxon_df = pd.read_csv("train_taxonomy.tsv", sep="\t", header=None, names=["EntryID", "taxon_id"])
train_df_merged = pd.merge(emb_df, taxon_df, on="EntryID")
# print("train_df_merged head after encoding:")
# print(train_df_merged.head())
# taxon id تضمين

# قراءة الملف بدون هيدر وتحديد أسماء الأعمدة
print("Applying one-hot encoding to taxon_id...")
# عمل one-hot encoding لعمود taxon_id
# fit encoder ثم transform
encoder = OneHotEncoder(sparse_output=False,handle_unknown="ignore")
encoder.fit(train_df_merged[["taxon_id"]])
one_hot = encoder.transform(train_df_merged[["taxon_id"]])
# حفظ الencoder لاستخدامه لاحقًا
joblib.dump(encoder, "taxon_encoder.joblib")
# تحويل الناتج إلى DataFrame مع أسماء الأعمدة
one_hot_df = pd.DataFrame(one_hot, columns=encoder.get_feature_names_out(["taxon_id"]))

# دمج one-hot مع EntryID إذا احتجت ذلك
final_train_df = pd.concat([train_df_merged.reset_index(drop=True), one_hot_df.reset_index(drop=True)], axis=1)
print("Train df head after encoding taxon_id and sequence embedding:")
print(final_train_df.head())
#  ربط التسلسلات المضمنة مع معرف التاكسون قبل ترميزها 

# تحميل التضمينات من مجلد test_embeddings
emb_dir = "test_embeddings"
embeddings = []
ids = []

for fname in os.listdir(emb_dir):
    if fname.endswith(".pt"):
        data = torch.load(os.path.join(emb_dir, fname))
        ids.append(data["entry_id"])
        emb = data["mean_representations"][12].numpy()  # غيّر 12 للطبقة التي استخدمتها
        embeddings.append(emb)

# تحويلهم إلى DataFrame
emb_df = pd.DataFrame(embeddings)
emb_df["EntryID"] = ids

# ربط التضمين مع taxon_id من ملف الاختبار
# عدل اسم العمود حسب ملفك (مثلاً EntryID أو ID أو accession)


# استخراج mapping EntryID/taxon_id من testsuperset.sample.fasta
mapping = []
with open("testsuperset.sample.fasta") as f:
    for line in f:
        if line.startswith(">"):
            header = line[1:].strip()
            parts = header.split()
            if len(parts) == 2:
                entry_id, taxon_id = parts
                mapping.append({"EntryID": entry_id, "taxon_id": taxon_id})
taxon_df = pd.DataFrame(mapping)

# توحيد نوع EntryID ليكون string في كلا الجدولين
emb_df["EntryID"] = emb_df["EntryID"].astype(str)
taxon_df["EntryID"] = taxon_df["EntryID"].astype(str)
# دمج التضمين مع taxon_id
print("Merging sequence embeddings with taxon_id for test data...")
test_df_merged = pd.merge(emb_df, taxon_df, on="EntryID")
# print("test_df_merged columns:", test_df_merged.columns.tolist())
# print(test_df_merged.head())
print("encoding taxon_id for test data...")
# ترميز معرف التاكسون لملفات الاختبار 
# تحميل encoder المدرب مسبقاً
encoder = joblib.load("taxon_encoder.joblib")
one_hot = encoder.transform(test_df_merged[["taxon_id"]])
one_hot_df = pd.DataFrame(one_hot, columns=encoder.get_feature_names_out(["taxon_id"]))

print("Merging one-hot encoded taxon_id with sequence embedding for test data...")
final_test_df = pd.concat([test_df_merged.reset_index(drop=True), one_hot_df.reset_index(drop=True)], axis=1)# إذا كان عندك EntryID
print("Test df merged head after encoding:")
print(final_test_df.head())

# ========================
# تجهيز بيانات الناتج الفعلي لبيانات التدريب
# بيانات الاختبار ليس لديها نتائج فعلية 
print("\nPreparing actual output labels for training data...")
# قراءة ملف train_terms.tsv
train_terms = pd.read_csv("train_terms.tsv",sep="\t")
print("train_terms shape:", train_terms.shape)
# Select first 1500 values for plotting
plot_df = train_terms['term'].value_counts().iloc[:100]

figure, axis = plt.subplots(1, 1, figsize=(12, 6))

bp = sns.barplot(ax=axis, x=np.array(plot_df.index), y=plot_df.values)
bp.set_xticklabels(bp.get_xticklabels(), rotation=90, size = 6)
axis.set_title('Top 100 frequent GO term IDs')
bp.set_xlabel("GO term IDs", fontsize = 12)
bp.set_ylabel("Count", fontsize = 12)
plt.show()

# Set the limit for label
num_of_labels = 1500

# Take value counts in descending order and fetch first 1500 `GO term ID` as labels
labels = train_terms['term'].value_counts().index[:num_of_labels].tolist()

# Fetch the train_terms data for the relevant labels only
train_terms_filtered = train_terms.loc[train_terms['term'].isin(labels)]



"""Let us plot the aspect values in the new **train_terms_filtered** dataframe using a pie chart."""

pie_df = train_terms_filtered['aspect'].value_counts()
palette_color = sns.color_palette('bright')
plt.pie(pie_df.values, labels=np.array(pie_df.index), colors=palette_color, autopct='%.0f%%')
plt.show()

#ترميز الاوت بوت الفعلي 
print("Creating multi-hot encoded actual labels for training data...")
# pivot table: كل EntryID صف، كل GO term عمود (1 إذا موجود، 0 إذا غير موجود)
print("Creating multi-hot encoded actual labels for training data...")
multi_hot = pd.crosstab(
    train_terms_filtered["EntryID"],
    train_terms_filtered["term"]).reset_index()

print(type(multi_hot.columns))
print("Multi-hot encoded terms (ACTUAL LABELS) head:")
print(multi_hot.head())

# دمج الناتج الفعلي مع بيانات التدريب
# final_train_df فيه الأعمدة: EntryID, التضمين, taxon_id, one-hot taxon_id ...
# multi_hot فيه: EntryID, GO:..., GO:..., ...

# دمج الاثنين على EntryID
train_ready = pd.merge(final_train_df, multi_hot, on="EntryID")
print("Train complete df head after merging with multi-hot terms:")
print(train_ready.head())

# تجهيز مدخلات ومخرجات الشبكة العصبية 

# حدد أعمدة GO terms (المخرجات)
label_columns = multi_hot.columns[1:]  # بدون EntryID

# المدخلات: كل الأعمدة ما عدا EntryID وأعمدة labels
X = train_ready.drop(columns=["EntryID"] + list(label_columns)).values
y = train_ready[label_columns].values
print("X shape:", X.shape)
print("y shape:", y.shape)
# شكل المدخلات
INPUT_SHAPE = (X.shape[1],)
num_of_labels = y.shape[1]
# بناء نموذج الشبكة العصبية
print("building the neural network model...")
model = tf.keras.Sequential([
    tf.keras.layers.BatchNormalization(input_shape=INPUT_SHAPE),
    tf.keras.layers.Dense(units=512, activation='relu'),
    tf.keras.layers.Dense(units=512, activation='relu'),
    tf.keras.layers.Dense(units=512, activation='relu'),
    tf.keras.layers.Dense(units=num_of_labels, activation='sigmoid')
])
# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=[
        'binary_accuracy', 
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.FalsePositives(name='fp'),
        tf.keras.metrics.FalseNegatives(name='fn'),
        tf.keras.metrics.TruePositives(name='tp'),
        tf.keras.metrics.TrueNegatives(name='tn')
    ],
)

# تقسيم البيانات إلى تدريب وتحقق
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=None
)

# تدريب الموديل
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=256,
    verbose=1
)
history_df = pd.DataFrame(history.history)

history_df.loc[:, ['loss']].plot(title="BinaryCross-entropy Loss function", color='red')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()

# Plot Binary Accuracy
history_df.loc[:, ['binary_accuracy']].plot(title="Binary Accuracy", color='green')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.show()

# Plot AUC
final_auc = history_df['auc'].iloc[-1]

history_df.loc[:, ['auc']].plot(title="Area Under Curve (AUC)", color='orange')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.show()

# Plot Precision
final_precision = history_df['precision'].iloc[-1]

history_df.loc[:, ['precision']].plot(title=f"Precision\nFinal = {final_precision:.4f}", color='blue')
plt.xlabel('Epoch')
plt.ylabel('Precision')
plt.show()

# Plot Recall
final_recall = history_df['recall'].iloc[-1]
history_df.loc[:, ['recall']].plot(title=f"Recall\nFinal = {final_recall:.4f}", color='purple')
plt.xlabel('Epoch')
plt.ylabel('Recall')
plt.show()

# Print final metrics

print(f"Final Training Metrics:")
print(f"BinaryCross-entropy Loss funcrtion:               {history_df['loss'].iloc[-1]:.4f}")
print(f"Binary Accuracy:    {history_df['binary_accuracy'].iloc[-1]:.4f}")
print(f"AUC (ROC):          {final_auc:.4f}")
print(f"Precision = {final_precision:.4f}: {final_precision*100:.1f}% of predicted positives are correct")
print(f"• Recall = {final_recall:.4f}: Model captures {final_recall*100:.1f}% of actual positives")
# Calculate F1 Score manually
f1_manual = 2 * (final_precision * final_recall) / (final_precision + final_recall)
print(f"• F1 Score = {f1_manual:.4f}: Harmonic mean of Precision and Recall")
print(f"{'='*60}")


# تقييم الموديل على بيانات التحقق
# بيانات لم يرها الموديل من قبل
print("\nEvaluating model Prediction on validation data...")
prediction_val = model.predict(X_val)
binary_val = (prediction_val >= 0.5).astype(int)
f1 = f1_score(y_val, binary_val, average='micro')
print(f"Validation F1 Score (micro) after the end of training: {f1:.4f}")
# ========================
# تقييم الموديل على بيانات الاختبار
print("\nEvaluating model Prediction on test data...")
# جهز X_test بنفس طريقة X
cols_to_drop = [col for col in ["EntryID", "taxon_id"] + list(one_hot_df.columns) if col in final_test_df.columns]
# X_test = final_test_df.drop(columns=cols_to_drop).values
X_test = final_test_df.drop(columns=cols_to_drop)
X_test = X_test.reindex(columns=train_ready.drop(columns=["EntryID"] + list(label_columns)).columns, fill_value=0)
X_test = X_test.values
prediction_test = model.predict(X_test,  batch_size=128, verbose=1)

# تحويل نتائج التنبؤ إلى 0/1 باستخدام عتبة 0.5
binary_prediction = (prediction_test >= 0.5).astype(int)

submission_prob = pd.DataFrame(prediction_test, columns=label_columns)
submission_prob.insert(0, "EntryID", final_test_df["EntryID"].values)
submission_long_prob = submission_prob.melt(id_vars="EntryID", var_name="term", value_name="probability")
submission_long_prob.to_csv("submission_prob.csv", index=False, sep="\t")
print("Submission file saved as submission_prob.csv")

model.save("protein_function_prediction_model.h5")