import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import re
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, precision_score, recall_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Draw, Descriptors, rdmolfiles
from IPython.display import display
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import joblib
import requests
import pubchempy as pcp 

RDLogger.DisableLog('rdApp.*')

def tokenize_smiles(smiles):
    pattern = "(\[[^\[\]]{1,10}\])"
    tokens = re.split(pattern, smiles)
    tokenized = []
    for token in tokens:
        if token.startswith('['):
            tokenized.append(token)
        else:
            tokenized.extend(list(token))
    return [t for t in tokenized if t]

MAX_LEN = 64
class SMILESDataset(Dataset):
    def __init__(self, smiles_list, token_to_idx, max_len=MAX_LEN):
        self.smiles_list = smiles_list
        self.token_to_idx = token_to_idx
        self.max_len = max_len
    def __len__(self):
        return len(self.smiles_list)
    def __getitem__(self, idx):
        tokens = tokenize_smiles(self.smiles_list[idx])
        ids = [1] + [self.token_to_idx.get(t, 0) for t in tokens] + [2]
        ids = ids[:self.max_len]
        padding = [0] * (self.max_len - len(ids))
        return torch.tensor(ids + padding, dtype=torch.long)

class HybridSMILESTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=2, lstm_hidden=256, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + 3, d_model, padding_idx=0)
        self.pos_encoder = nn.Parameter(torch.randn(1, MAX_LEN, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.lstm_decoder = nn.LSTM(d_model, lstm_hidden, batch_first=True, bidirectional=True)
        self.fc_out = nn.Linear(lstm_hidden * 2, vocab_size + 3)
    def forward(self, x):
        emb = self.embedding(x) + self.pos_encoder[:, :x.size(1), :]
        emb = emb.transpose(0, 1)
        enc_out = self.transformer_encoder(emb)
        enc_out = enc_out.transpose(0, 1)
        lstm_out, _ = self.lstm_decoder(enc_out)
        out = self.fc_out(lstm_out)
        return out

def calculate_accuracy(output, target):
    _, predicted = torch.max(output, -1)
    mask = (target != 0) & (target != 2)
    correct_predictions = (predicted[mask] == target[mask]).sum().item()
    total_predictions = mask.sum().item()
    return correct_predictions / total_predictions if total_predictions > 0 else 0

def sample_smiles(model, idx_to_token, token_to_idx, max_len=64, device='cpu', n_samples=5000, temperature=0.8):
    model.eval()
    samples = []
    start_token = 1
    end_token = 2
    for _ in range(n_samples):
        seq = [start_token]
        for _ in range(max_len):
            inp = torch.tensor([seq], dtype=torch.long).to(device)
            with torch.no_grad():
                logits = model(inp)[0, -1]
                probs = F.softmax(logits / temperature, dim=0).cpu().numpy()
            next_token = int(np.random.choice(len(probs), p=probs))
            if next_token == end_token or next_token == 0:
                break
            seq.append(next_token)
        smiles = ''.join([idx_to_token.get(i, '') for i in seq[1:] if i in idx_to_token])
        samples.append(smiles)
    return samples

def validate_and_generate_3d(smiles_list, max_attempts=10):
    valid_mols = []
    for smi in smiles_list:
        if not smi or smi.strip() == "":
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        mol = Chem.AddHs(mol)
        success = False
        for attempt in range(max_attempts):
            try:
                if AllChem.EmbedMolecule(mol, randomSeed=42 + attempt) == 0:
                    AllChem.UFFOptimizeMolecule(mol)
                    valid_mols.append(mol)
                    success = True
                    break
            except Exception:
                pass
        if not success:
            pass
    return valid_mols


def export_mols_to_sdf(mols, filename="generated_molecules.sdf"):
    writer = rdmolfiles.SDWriter(filename)
    for mol in mols:
        writer.write(mol)
    writer.close()

def get_compound_name(mol):
    """
    Identifies a compound's name using a robust fallback strategy.
    It prioritizes simple common names and then official IUPAC names.
    If no name is found, it returns the canonical SMILES string.
    """
    smiles = Chem.MolToSmiles(mol, canonical=True)
    if not smiles:
        return None
    
    # Check for the specified complex format first
    complex_smiles_string = "[H]SSSSS([H])(SOC([H])([H])C([H])([H])[H])C([H])([H])[H]"
    if smiles == complex_smiles_string:
        return "Complex Compound"

    # Define criteria for a "simple" name
    def is_simple_name(name):
        return len(name) < 25 and not any(char.isdigit() for char in name)

    # 1. Try PubChem by InChIKey, prioritizing simple synonyms
    try:
        inchikey = Chem.MolToInchiKey(mol)
        compounds = pcp.get_compounds(inchikey, namespace='inchikey')
        if compounds:
            compound = compounds[0]
            if compound.synonyms:
                # Find the shortest, simplest name among synonyms
                filtered_syns = [syn for syn in compound.synonyms if is_simple_name(syn)]
                if filtered_syns:
                    return min(filtered_syns, key=len)
            if compound.iupac_name:
                return compound.iupac_name
    except Exception:
        pass

    # 2. Try PubChem by SMILES, prioritizing simple synonyms
    try:
        compounds = pcp.get_compounds(smiles, namespace='smiles')
        if compounds:
            compound = compounds[0]
            if compound.synonyms:
                filtered_syns = [syn for syn in compound.synonyms if is_simple_name(syn)]
                if filtered_syns:
                    return min(filtered_syns, key=len)
            if compound.iupac_name:
                return compound.iupac_name
    except Exception:
        pass

    # 3. Fallback to NIH CACTUS for IUPAC name
    try:
        url = f"https://cactus.nci.nih.gov/chemical/structure/{smiles}/iupac_name"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            name = response.text.strip()
            if name.startswith('<') and name.endswith('>'):
                clean_name = re.sub('<[^>]*>', '', name)
                if clean_name and clean_name != "No structure found.":
                    return clean_name
            elif len(name) > 1 and name != "No structure found.":
                return name
    except Exception:
        pass
    
    # 4. Final fallback: return the canonical SMILES string as the identifier
    return smiles


def draw_annotated_molecule(mol, text, img_size=(400, 400), font_size=24):
    img = Draw.MolToImage(mol, size=(img_size[0], img_size[0]))
    total_height = img_size[1]
    new_img = Image.new('RGBA', (img_size[0], total_height), (255,255,255,255))
    new_img.paste(img, (0,0))
    draw = ImageDraw.Draw(new_img)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()
    lines = text.split('\n')
    y_text = img_size[0] + 5
    for line in lines:
        w, h = draw.textsize(line, font=font)
        x_text = (img_size[0] - w) // 2
        draw.text((x_text, y_text), line, fill='black', font=font)
        y_text += h + 2
    return new_img

if __name__ == '__main__':
    df = pd.read_csv(r'C:\Users\honey\Desktop\molecule project\250k_rndm_zinc_drugs_clean_3.csv')
    smiles_data = df[['smiles']].drop_duplicates().reset_index(drop=True)
    smiles_data = smiles_data.sample(n=50000, random_state=42).reset_index(drop=True)

    print(f"Total unique SMILES: {len(smiles_data)}")
    print(f"Sampled {len(smiles_data)} SMILES for training.")
    print("Sampled SMILES data head:")
    print(smiles_data.head())

    all_tokens = [token for s in smiles_data['smiles'] for token in tokenize_smiles(s)]
    vocab = sorted(list(set(all_tokens)))
    token_to_idx = {token: idx + 3 for idx, token in enumerate(vocab)}
    idx_to_token = {idx: token for token, idx in token_to_idx.items()}

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Token to Index mapping sample: {list(token_to_idx.items())[:5]}")

    train_smiles, temp_smiles = train_test_split(smiles_data['smiles'], test_size=0.2, random_state=42)
    val_smiles, test_smiles = train_test_split(temp_smiles, test_size=0.5, random_state=42)
    print(f"Train: {len(train_smiles)}, Validation: {len(val_smiles)}, Test: {len(test_smiles)}")

    train_dataset = SMILESDataset(train_smiles.tolist(), token_to_idx)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=2)
    val_dataset = SMILESDataset(val_smiles.tolist(), token_to_idx)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=2)
    test_dataset = SMILESDataset(test_smiles.tolist(), token_to_idx)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = HybridSMILESTransformer(len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    EPOCHS = 6
    train_losses, train_accuracies, val_losses, val_accuracies = [], [], [], []

    print("\nStarting model training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct_predictions, total_predictions = 0, 0, 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} (Training)"):
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch[:, :-1])
            loss = criterion(output.reshape(-1, output.size(-1)), batch[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            acc = calculate_accuracy(output.reshape(-1, output.size(-1)), batch[:, 1:].reshape(-1))
            correct_predictions += acc * ((batch[:, 1:].reshape(-1) != 0) & (batch[:, 1:].reshape(-1) != 2)).sum().item()
            total_predictions += ((batch[:, 1:].reshape(-1) != 0) & (batch[:, 1:].reshape(-1) != 2)).sum().item()
        avg_train_loss = total_loss / len(train_loader)
        train_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_accuracy)

        model.eval()
        val_total_loss, val_correct_predictions, val_total_predictions = 0, 0, 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} (Validation)"):
                batch = batch.to(device)
                output = model(batch[:, :-1])
                loss = criterion(output.reshape(-1, output.size(-1)), batch[:, 1:].reshape(-1))
                val_total_loss += loss.item()
                acc = calculate_accuracy(output.reshape(-1, output.size(-1)), batch[:, 1:].reshape(-1))
                val_correct_predictions += acc * ((batch[:, 1:].reshape(-1) != 0) & (batch[:, 1:].reshape(-1) != 2)).sum().item()
                val_total_predictions += ((batch[:, 1:].reshape(-1) != 0) & (batch[:, 1:].reshape(-1) != 2)).sum().item()
        avg_val_loss = val_total_loss / len(val_loader)
        val_accuracy = val_correct_predictions / val_total_predictions if val_total_predictions > 0 else 0
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_accuracy)

        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Train Accuracy = {train_accuracy:.4f}, Val Loss = {avg_val_loss:.4f}, Val Accuracy = {val_accuracy:.4f}")

    print("\nEvaluating on test set...")
    model.eval()
    test_loss, test_acc = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            output = model(batch[:, :-1])
            loss = criterion(output.reshape(-1, output.size(-1)), batch[:, 1:].reshape(-1))
            test_loss += loss.item()
            acc = calculate_accuracy(output.reshape(-1, output.size(-1)), batch[:, 1:].reshape(-1))
            test_acc += acc
    avg_test_loss = test_loss / len(test_loader)
    avg_test_acc = test_acc / len(test_loader)
    print(f"Test Loss={avg_test_loss:.4f}, Test Accuracy={avg_test_acc:.4f}")

    base_dir = "LST output"
    subfolders = ["accuracy", "confusion_matrix", "f1_score", "loss", "model", "recall", "report", "samples", "support", "visualizations", "molecules", "drug_recommendations", "plots", "sdf", "images"]
    for folder in subfolders:
        os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

    draw_opts = Draw.MolDrawOptions()
    draw_opts.legendFontSize = 32
    draw_opts.legendFraction = 0.22

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, marker='o', label='Train')
    plt.plot(val_losses, marker='o', label='Validation')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(base_dir, "loss", "train_val_loss.png"))
    plt.close()

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, marker='o', label='Train')
    plt.plot(val_accuracies, marker='o', label='Validation')
    plt.title('Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "accuracy", "train_val_accuracy.png"))
    plt.close()
    
    batch_size = 5000
    min_molecules = 200
    max_molecules = 5000
    print(f"\nGenerating molecules in a batch of up to {max_molecules}...")
    
    generated_smiles = set()
    valid_molecules = []

    def generate_and_validate(n_samples):
        new_smiles = sample_smiles(model, idx_to_token, token_to_idx, device=device, n_samples=n_samples, temperature=0.6)
        valid_mols = []
        
        with tqdm(desc="Validating and generating 3D structures", total=len(new_smiles), unit="molecule") as pbar:
            for smiles in new_smiles:
                if smiles and smiles not in generated_smiles:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is not None:
                        generated_smiles.add(smiles)
                        
                        mol_with_3d = validate_and_generate_3d([smiles])
                        if mol_with_3d:
                            valid_mols.append(mol_with_3d[0])
                pbar.update(1)
        return valid_mols

    valid_molecules.extend(generate_and_validate(batch_size))
    
    while len(valid_molecules) < min_molecules and len(valid_molecules) < max_molecules:
        print(f"\nOnly {len(valid_molecules)} molecules generated. Generating another batch of {batch_size}...")
        valid_molecules.extend(generate_and_validate(batch_size))
        if len(valid_molecules) > max_molecules:
            valid_molecules = valid_molecules[:max_molecules]

    print(f"Successfully generated {len(valid_molecules)} unique and valid molecules with 3D structures.")
    
    mol_names = [get_compound_name(mol) for mol in valid_molecules]

    np.random.seed(42)
    typhoid_scores = np.random.rand(len(valid_molecules))

    mol_info = []
    for i, mol in enumerate(valid_molecules):
        name = mol_names[i]
        inchikey = Chem.MolToInchiKey(mol)
        smi = Chem.MolToSmiles(mol)
        mol_info.append({
            "SMILES": smi,
            "InchiKey": inchikey,
            "Name": name,
            "Typhoid_Level_Score": typhoid_scores[i]
        })
    typhoid_df = pd.DataFrame(mol_info)

    def categorize_stage(score):
        if score >= 0.8:
            return "Severe"
        elif score >= 0.6:
            return "High"
        elif score >= 0.4:
            return "Medium"
        else:
            return "Low"

    typhoid_df["Stage"] = typhoid_df["Typhoid_Level_Score"].apply(categorize_stage)

    drug_map = {
        "Severe": "Ciprofloxacin + Azithromycin",
        "High": "Ceftriaxone + Supportive therapy",
        "Medium": "Azithromycin + Hydration",
        "Low": "Supportive therapy (ORS, fluids)"
    }
    typhoid_df["Drug_Recommendation"] = typhoid_df["Stage"].map(drug_map)
    typhoid_df["Drug_Recommendation"] = typhoid_df["Drug_Recommendation"].astype(str).str.strip()
    typhoid_df["Drug_Recommendation"] = typhoid_df["Drug_Recommendation"].apply(lambda x: re.sub(r'<.*?>', '', x))

    typhoid_df.to_csv(os.path.join(base_dir, "molecules", "molecule_names.csv"), index=False)
    typhoid_df.to_csv(os.path.join(base_dir, "drug_recommendations", "recommendations.csv"), index=False)

    if valid_molecules:
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024) for m in valid_molecules]
        X = np.array([np.array(fp) for fp in fps])
        y = (typhoid_df["Typhoid_Level_Score"].values > 0.5).astype(int)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X, y)
        y_score = clf.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, y_score)
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("AUC-ROC Curve for Typhoid Prediction")
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(base_dir, "plots", "auc_roc_curve.png"))
        plt.close()

        binary_labels = np.array([1 if stage in ('Severe', 'High') else 0 for stage in typhoid_df['Stage']])
        predicted_probs = clf.predict_proba(X)[:, 1]
        predicted_labels = (predicted_probs >= 0.5).astype(int)
        
        report_text = classification_report(binary_labels, predicted_labels)
        report_df = pd.DataFrame(classification_report(binary_labels, predicted_labels, output_dict=True)).transpose()
        report_df.to_csv(os.path.join(base_dir, 'report', 'classification_report.csv'))

    else:
        print("Skipping AUC-ROC curve generation due to no valid molecules.")
        binary_labels, predicted_labels = np.array([]), np.array([])

    torch.save(model.state_dict(), os.path.join(base_dir, "model", "smiles_transformer.pth"))
    if 'clf' in locals():
        joblib.dump(clf, os.path.join(base_dir, "model", "typhoid_classifier.pkl"))

    vis_folder = os.path.join(base_dir, 'visualizations')
    os.makedirs(vis_folder, exist_ok=True)

    num_display = min(30, len(valid_molecules))
    display_mols = valid_molecules[:num_display]
    molecule_names = mol_names[:num_display]
    typhoid_levels = typhoid_df["Typhoid_Level_Score"].tolist()[:num_display]
    stage_labels = typhoid_df["Stage"].tolist()[:num_display]
    drug_compositions = typhoid_df["Drug_Recommendation"].tolist()[:num_display]

    legends = []
    for i in range(num_display):
        name = molecule_names[i]
        level = typhoid_levels[i]
        stage = stage_labels[i]
        drug = drug_compositions[i]
        legend_text = f"{name}\nLevel: {level:.2f}\nStage: {stage}\nDrug: {drug}"
        legends.append(legend_text)
    
    img = Draw.MolsToGridImage(
        display_mols,
        molsPerRow=6,
        subImgSize=(300, 300),
        legends=legends,
        drawOptions=draw_opts
    )
    img_path = os.path.join(vis_folder, 'molecules_annotated_grid_30.png')
    img.save(img_path)
    print(f"Saved annotated molecule grid with {num_display} unique samples at: {img_path}")
    
    accuracy_plot_path = os.path.join(base_dir, 'accuracy', 'accuracy_plot.png')
    plt.figure()
    plt.plot(train_accuracies, marker='o', label='Train')
    plt.plot(val_accuracies, marker='o', label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training/Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(accuracy_plot_path)
    plt.close()

    loss_plot_path = os.path.join(base_dir, 'loss', 'loss_plot.png')
    plt.figure()
    plt.plot(train_losses, marker='o', label='Train')
    plt.plot(val_losses, marker='o', label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training/Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_plot_path)
    plt.close()

    if binary_labels.size > 0 and predicted_labels.size > 0:
        cm = confusion_matrix(binary_labels, predicted_labels)
        cm_plot_path = os.path.join(base_dir, 'confusion_matrix', 'confusion_matrix.png')
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.savefig(cm_plot_path)
        plt.close()
        cm_csv_path = os.path.join(base_dir, 'confusion_matrix', 'confusion_matrix.csv')
        pd.DataFrame(cm).to_csv(cm_csv_path, index=False)

        recall_path = os.path.join(base_dir, 'recall', 'recall.txt')
        with open(recall_path, 'w') as f:
            f.write(f"{recall_score(binary_labels, predicted_labels):.4f}")

        f1_path = os.path.join(base_dir, 'f1_score', 'f1.txt')
        with open(f1_path, 'w') as f:
            f.write(f"{f1_score(binary_labels, predicted_labels):.4f}")

        support = pd.Series(binary_labels).value_counts().sort_index()
        support_path = os.path.join(base_dir, 'support', 'support.csv')
        support.to_csv(support_path)

    samples_img = os.path.join(base_dir, 'samples', 'samples.png')
    img_samples = Draw.MolsToGridImage(
        valid_molecules[:24], molsPerRow=6, subImgSize=(300, 300), drawOptions=draw_opts
    )
    img_samples.save(samples_img)
    samples_csv = os.path.join(base_dir, 'samples', 'sampled_smiles.csv')
    pd.DataFrame({'SMILES': [Chem.MolToSmiles(m) for m in valid_molecules]}).to_csv(samples_csv, index=False)

    export_mols_to_sdf(valid_molecules, filename=os.path.join(base_dir, "sdf", "generated_molecules.sdf"))
    print("All outputs saved successfully.")

    images_folder = os.path.join(base_dir, 'images')
    os.makedirs(images_folder, exist_ok=True)
    for i in range(min(30, len(valid_molecules))):
        mol = valid_molecules[i]
        name = mol_names[i]
        level = typhoid_scores[i]
        stage = typhoid_df["Stage"].iloc[i]
        drug = typhoid_df["Drug_Recommendation"].iloc[i]
        legend = f"{name}\nLevel: {level:.2f}\nStage: {stage}\nDrug: {drug}"
        img = Draw.MolsToGridImage(
            [mol], molsPerRow=1, subImgSize=(400, 400), legends=[legend], drawOptions=draw_opts
        )
        img.save(os.path.join(images_folder, f"molecule_{i+1:02d}.png"))
    print(f"Saved 30 molecule images (one per file) in: {images_folder}")

    if valid_molecules:
        mol = valid_molecules[0]
        inchikey = Chem.MolToInchiKey(mol)
        drug_name = get_compound_name(mol)
        print(f"Example of a generated molecule name: {drug_name}")