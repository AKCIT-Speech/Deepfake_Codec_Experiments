from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
from data.LA_dataset import LATokensDataset
from data.WILD_dataset import WILDTokensDataset


def train_decision_tree(train_set, val_set):
    # Prepare data
    X_train, y_train = [], []
    
    for i in range(len(train_set)):
        tokens, labels = train_set[i]
        X_train.append(tokens.numpy().flatten())
        y_train.append(labels.numpy())

    X_val, y_val = [], []
    for i in range(len(val_set)):
        tokens, labels = val_set[i]
        X_val.append(tokens.numpy().flatten())
        y_val.append(labels.numpy())

    # Train Decision Tree
    clf = DecisionTreeClassifier()
    clf.fit(X_train, y_train)

    # Validate Decision Tree
    y_pred = clf.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"Decision Tree Validation Accuracy: {accuracy}")
    return clf

def test_decision_tree(clf, test_set, class_names):
    X_test, y_test = [], []
    for i in range(len(test_set)):
        tokens, labels = test_set[i]
        X_test.append(tokens.numpy().flatten())
        y_test.append(labels.numpy())

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Decision Tree Test Accuracy: {accuracy}")

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, class_names)

def plot_confusion_matrix(cm, class_names):
    os.makedirs('plots', exist_ok=True)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('plots/tree_confusion_matrix.png')

def train_naive_bayes(train_set, val_set):
    # Prepare data
    X_train, y_train = [], []
    for i in range(len(train_set)):
        tokens, labels = train_set[i]
        X_train.append(tokens.numpy().flatten())
        y_train.append(labels.numpy())

    X_val, y_val = [], []
    for i in range(len(val_set)):
        tokens, labels = val_set[i]
        X_val.append(tokens.numpy().flatten())
        y_val.append(labels.numpy())

    # Train Naive Bayes
    clf = GaussianNB()
    clf.fit(X_train, y_train)

    # Validate Naive Bayes
    y_pred = clf.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"Naive Bayes Validation Accuracy: {accuracy}")
    return clf

def test_naive_bayes(clf, test_set, class_names):
    X_test, y_test = [], []
    for i in range(len(test_set)):
        tokens, labels = test_set[i]
        X_test.append(tokens.numpy().flatten())
        y_test.append(labels.numpy())

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Naive Bayes Test Accuracy: {accuracy}")

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, class_names)

def train_svm(train_set, val_set):
    # Prepare data
    X_train, y_train = [], []
    for i in range(len(train_set)):
        tokens, labels = train_set[i]
        X_train.append(tokens.numpy().flatten())
        y_train.append(labels.numpy())

    X_val, y_val = [], []
    for i in range(len(val_set)):
        tokens, labels = val_set[i]
        X_val.append(tokens.numpy().flatten())
        y_val.append(labels.numpy())

    # Train SVM
    clf = SVC()
    clf.fit(X_train, y_train)

    # Validate SVM
    y_pred = clf.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"SVM Validation Accuracy: {accuracy}")
    return clf

def test_svm(clf, test_set, class_names):
    X_test, y_test = [], []
    for i in range(len(test_set)):
        tokens, labels = test_set[i]
        X_test.append(tokens.numpy().flatten())
        y_test.append(labels.numpy())

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"SVM Test Accuracy: {accuracy}")

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, class_names)

def main():
    # Setups
    torch.manual_seed(0)
    batch_size = 128
    epochs = 20
    codec_model = 'xcodec-2_tokens'

    # Prepare data
    split = 'train'
    tokens_dir = f"/workspace/datasets/LA/{codec_model}_{split}"
    txt_file = f"/workspace/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trn.txt"
    train_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    split = 'dev'
    tokens_dir = f"/workspace/datasets/LA/{codec_model}_{split}"
    txt_file = f"/workspace/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
    val_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    split = 'eval'
    tokens_dir = f"/workspace/biometria/alexandre/datasets/LA/{codec_model}_{split}"
    txt_file = f"/workspace/biometria/alexandre/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
    test_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    # split = 'eval'
    # tokens_dir = f"/workspace/biometria/alexandre/datasets/release_in_the_wild/all"
    # txt_file = f"/workspace/biometria/alexandre/datasets/release_in_the_wild/meta.csv"
    # wild_set = WILDTokensDataset(csv_file=txt_file, tokens_dir=tokens_dir)

    class_names = ['bonafide', 'spoof']

    # Train Decision Tree
    clf_tree = train_decision_tree(train_set, val_set)
    # Test Decision Tree
    # test_decision_tree(clf_tree, wild_set, class_names)
    test_decision_tree(clf_tree, test_set, class_names)

    # Train Naive Bayes
    clf_nb = train_naive_bayes(train_set, val_set)
    # Test Naive Bayes
    # test_naive_bayes(clf_nb, wild_set, class_names)
    test_naive_bayes(clf_nb, test_set, class_names)

    # Train SVM
    clf_svm = train_svm(train_set, val_set)
    # Test SVM
    # test_svm(clf_svm, wild_set, class_names)
    test_svm(clf_svm, test_set, class_names)

if __name__ == "__main__":
    main()