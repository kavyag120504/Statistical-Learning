import pandas as pd, os
from sklearn.model_selection import train_test_split

VALID_AA   = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN    = 5
MAX_LEN    = 50
VAL_FRAC   = 0.15
RAND_STATE = 42
OUT_DIR    = r'd:\Projects\Statistical-Learning\data\clean'
RAW_DIR    = r'd:\Projects\Statistical-Learning\data\raw\mrsa'

os.makedirs(OUT_DIR, exist_ok=True)

def clean(df):
    df = df.copy()
    df['sequence'] = df['sequence'].astype(str).str.strip().str.upper()
    df = df[df['sequence'].apply(lambda s: bool(s) and all(c in VALID_AA for c in s))]
    df['length'] = df['sequence'].str.len()
    df = df[(df['length'] >= MIN_LEN) & (df['length'] <= MAX_LEN)]
    df['label']  = df['label'].astype(int)
    return df.reset_index(drop=True)

# Load train
train_raw = pd.read_excel(os.path.join(RAW_DIR, 'SCMRSA_train.xlsx'))
train_raw.columns = ['sequence','label']
train_raw['source'] = 'UniDL4'

# Load test
test_raw = pd.read_excel(os.path.join(RAW_DIR, 'SCMRSA_test.xlsx'))
test_raw.columns = ['sequence','label']
test_raw['source'] = 'UniDL4'

train_clean = clean(train_raw)
test_clean  = clean(test_raw)

# Remove from train any seq in test
test_seqs = set(test_clean['sequence'])
train_clean = train_clean[~train_clean['sequence'].isin(test_seqs)].reset_index(drop=True)

# Deduplicate train (keep active if conflict)
train_clean = train_clean.sort_values(['sequence','label'], ascending=[True,False])
train_clean = train_clean.drop_duplicates('sequence', keep='first').reset_index(drop=True)

# Val split from train
train_df, val_df = train_test_split(
    train_clean, test_size=VAL_FRAC,
    stratify=train_clean['label'], random_state=RAND_STATE
)
train_df = train_df.copy(); train_df['split'] = 'train'
val_df   = val_df.copy();   val_df['split']   = 'val'
test_clean = test_clean.copy(); test_clean['split'] = 'test'

final = pd.concat([train_df, val_df, test_clean], ignore_index=True)
final['dataset'] = 'mrsa'
final['length']  = final['sequence'].str.len()
final = final[['dataset','sequence','length','label','split','source']]

out_path = os.path.join(OUT_DIR, 'mrsa.csv')
final.to_csv(out_path, index=False)

print('='*55)
print('  MRSA DATASET READY')
print('='*55)
for sp in ['train','val','test']:
    p = final[final['split']==sp]
    print('{:6s}  rows={:4d}  active={:3d}  inactive={:3d}  len {}/{:.1f}/{}'.format(
        sp.upper(), len(p),
        int((p['label']==1).sum()), int((p['label']==0).sum()),
        p['length'].min(), p['length'].mean(), p['length'].max()))
print('\nSaved to:', out_path)
print('Columns:', list(final.columns))
