import numpy as np
import re


def calculate_multiclass_metrics(y_true, y_pred, actural_class):
    """计算多分类混淆矩阵及宏观平均指标。

    指标包含 accuracy、precision、recall、f1_score，其中后三者按
    ``actural_class`` 做宏观平均（而非按实际出现的类别数平均）。

    参数:
        y_true: 真实标签列表。
        y_pred: 预测标签列表。
        actural_class: 类别总数（用于宏观平均的分母）。

    返回:
        dict: {"confusion_matrix": ndarray, "accuracy": float,
               "precision": float, "recall": float, "f1_score": float}
    """
    if not y_true:
        size = int(actural_class) if actural_class else 0
        conf_matrix = np.zeros((size, size), dtype=int)
        return {
            "confusion_matrix": conf_matrix,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
        }

    all_labels = list(set(y_true).union(set(y_pred)))

    num_classes = len(all_labels)
    conf_matrix = np.zeros((num_classes, num_classes), dtype=int)

    label_to_index = {label: idx for idx, label in enumerate(all_labels)}

    for t, p in zip(y_true, y_pred):
        true_index = label_to_index[t]
        pred_index = label_to_index[p]
        conf_matrix[true_index][pred_index] += 1

    accuracy = sum(conf_matrix[i][i] for i in range(num_classes)) / len(y_true)

    precision_per_class = []
    for i in range(num_classes):
        tp = conf_matrix[i][i]
        fp = sum(conf_matrix[:, i]) - tp
        precision = tp / (tp + fp) if (tp + fp) != 0 else 0
        precision_per_class.append(precision)
    precision = np.sum(precision_per_class) / actural_class

    recall_per_class = []
    for i in range(num_classes):
        tp = conf_matrix[i][i]
        fn = sum(conf_matrix[i, :]) - tp
        recall = tp / (tp + fn) if (tp + fn) != 0 else 0
        recall_per_class.append(recall)
    recall = np.sum(recall_per_class) / actural_class

    f1_per_class = []
    for i in range(num_classes):
        precision_each_class = precision_per_class[i]
        recall_each_class = recall_per_class[i]
        if (precision_each_class + recall_each_class) != 0:
            f1 = 2 * (precision_each_class * recall_each_class) / (precision_each_class + recall_each_class)
        else:
            f1 = 0
        f1_per_class.append(f1)
    f1 = np.sum(f1_per_class) / actural_class

    return {
        "confusion_matrix": conf_matrix,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def has_word(sentence, word):
    """判断 sentence 中是否包含完整单词 word（使用单词边界匹配）。"""
    pattern = r"\b" + re.escape(word) + r"\b"
    match = re.search(pattern, sentence)
    if match:
        return True
    else:
        return False


def label_regular(output):
    """将 LLM 输出的自由文本映射为二分类与多分类标签。

    返回:
        tuple: (bina_predict_label, multiclass_predict_label)。
               bina: 1=fake, 0=real, None=无法识别；
               multiclass: 1=textual, 2=visual, 3=mismatch, 0=original, None=无法识别。
    """
    eval = VQAEval()
    output_text = str(output or "").lower()
    if (
        "finish[text refute]" in output_text
        or "finish[text refutes]" in output_text
        or eval.evaluate(output, 'Finish[TEXT REFUTE]')
        or eval.evaluate(output, 'Finish[TEXT REFUTES]')
    ):
        bina_predict_label = 1
        multiclass_predict_label = 1
    elif (
        "finish[image refute]" in output_text
        or "finish[image refutes]" in output_text
        or eval.evaluate(output, 'Finish[IMAGE REFUTE]')
        or eval.evaluate(output, 'Finish[IMAGE REFUTES]')
    ):
        bina_predict_label = 1
        multiclass_predict_label = 2
    elif eval.evaluate(output, 'Finish[MISMATCH]'):
        bina_predict_label = 1
        multiclass_predict_label = 3
    elif eval.evaluate(output, 'Finish[ORIGINAL]') or eval.evaluate(output, 'Finish[MATCH]'):
        bina_predict_label = 0
        multiclass_predict_label = 0
    else:
        bina_predict_label = None
        multiclass_predict_label = None
    return bina_predict_label, multiclass_predict_label


class VQAEval:
    """VQA 风格答案匹配器（继承自 VQA 评测标准）。

    核心能力：通过规范化（标点去除、大小写统一、数字/冠词标准化、
    缩略展开）后，用精确单词匹配判断答案是否正确。
    """
    def __init__(self):
        self.contractions = {
            "aint": "ain't",
            "arent": "aren't",
            "cant": "can't",
            "couldve": "could've",
            "couldnt": "couldn't",
            "couldn'tve": "couldn't've",
            "couldnt've": "couldn't've",
            "didnt": "didn't",
            "doesnt": "doesn't",
            "dont": "don't",
            "hadnt": "hadn't",
            "hadnt've": "hadn't've",
            "hadn'tve": "hadn't've",
            "hasnt": "hasn't",
            "havent": "haven't",
            "hed": "he'd",
            "hed've": "he'd've",
            "he'dve": "he'd've",
            "hes": "he's",
            "howd": "how'd",
            "howll": "how'll",
            "hows": "how's",
            "Id've": "I'd've",
            "I'dve": "I'd've",
            "Im": "I'm",
            "Ive": "I've",
            "isnt": "isn't",
            "itd": "it'd",
            "itd've": "it'd've",
            "it'dve": "it'd've",
            "itll": "it'll",
            "let's": "let's",
            "maam": "ma'am",
            "mightnt": "mightn't",
            "mightnt've": "mightn't've",
            "mightn'tve": "mightn't've",
            "mightve": "might've",
            "mustnt": "mustn't",
            "mustve": "must've",
            "neednt": "needn't",
            "notve": "not've",
            "oclock": "o'clock",
            "oughtnt": "oughtn't",
            "ow's'at": "'ow's'at",
            "'ows'at": "'ow's'at",
            "'ow'sat": "'ow's'at",
            "shant": "shan't",
            "shed've": "she'd've",
            "she'dve": "she'd've",
            "she's": "she's",
            "shouldve": "should've",
            "shouldnt": "shouldn't",
            "shouldnt've": "shouldn't've",
            "shouldn'tve": "shouldn't've",
            "somebody'd": "somebodyd",
            "somebodyd've": "somebody'd've",
            "somebody'dve": "somebody'd've",
            "somebodyll": "somebody'll",
            "somebodys": "somebody's",
            "someoned": "someone'd",
            "someoned've": "someone'd've",
            "someone'dve": "someone'd've",
            "someonell": "someone'll",
            "someones": "someone's",
            "somethingd": "something'd",
            "somethingd've": "something'd've",
            "something'dve": "something'd've",
            "somethingll": "something'll",
            "thats": "that's",
            "thered": "there'd",
            "thered've": "there'd've",
            "there'dve": "there'd've",
            "therere": "there're",
            "theres": "there's",
            "theyd": "they'd",
            "theyd've": "they'd've",
            "they'dve": "they'd've",
            "theyll": "they'll",
            "theyre": "they're",
            "theyve": "they've",
            "twas": "'twas",
            "wasnt": "wasn't",
            "wed've": "we'd've",
            "we'dve": "we'd've",
            "weve": "we've",
            "werent": "weren't",
            "whatll": "what'll",
            "whatre": "what're",
            "whats": "what's",
            "whatve": "what've",
            "whens": "when's",
            "whered": "where'd",
            "wheres": "where's",
            "whereve": "where've",
            "whod": "who'd",
            "whod've": "who'd've",
            "who'dve": "who'd've",
            "wholl": "who'll",
            "whos": "who's",
            "whove": "who've",
            "whyll": "why'll",
            "whyre": "why're",
            "whys": "why's",
            "wont": "won't",
            "wouldve": "would've",
            "wouldnt": "wouldn't",
            "wouldnt've": "wouldn't've",
            "wouldn'tve": "wouldn't've",
            "yall": "y'all",
            "yall'll": "y'all'll",
            "y'allll": "y'all'll",
            "yall'd've": "y'all'd've",
            "y'alld've": "y'all'd've",
            "y'all'dve": "y'all'd've",
            "youd": "you'd",
            "youd've": "you'd've",
            "you'dve": "you'd've",
            "youll": "you'll",
            "youre": "you're",
            "youve": "you've",
        }
        self.manualMap = {
            "none": "0",
            "zero": "0",
            "one": "1",
            "two": "2",
            "three": "3",
            "four": "4",
            "five": "5",
            "six": "6",
            "seven": "7",
            "eight": "8",
            "nine": "9",
            "ten": "10",
        }
        self.articles = ["a", "an", "the"]

        self.periodStrip = re.compile(r"(?!<=\d)(\.)(?!\d)")
        self.commaStrip = re.compile(r"(\d)(\,)(\d)")
        self.punct = [
            ";",
            r"/",
            "[",
            "]",
            '"',
            "{",
            "}",
            "(",
            ")",
            "=",
            "+",
            "\\",
            "_",
            "-",
            ">",
            "<",
            "@",
            "`",
            ",",
            "?",
            "!",
        ]

    def evaluate(self, answer, gt_answers):
        """判断 answer 是否与任一 gt_answers 匹配（规范化后精确单词匹配）。

        参数:
            answer: 模型输出文本。
            gt_answers: 单个字符串或字符串列表。

        返回:
            int: 1 表示命中，0 表示未命中。
        """
        answer = answer.replace("\n", " ")
        answer = answer.replace("\t", " ")
        answer = answer.strip()
        answer = self.processPunctuation(answer)
        answer = self.processDigitArticle(answer)
        if type(gt_answers) == list:
            for i in range(len(gt_answers)):
                gt_answers[i] = gt_answers[i].replace("\n", " ")
                gt_answers[i] = gt_answers[i].replace("\t", " ")
                gt_answers[i] = gt_answers[i].strip()
                gt_answers[i] = self.processPunctuation(gt_answers[i])
                gt_answers[i] = self.processDigitArticle(gt_answers[i])
                if has_word(answer, gt_answers[i]):
                    return 1
            return 0
        else:
            gt_answers = gt_answers.replace("\n", " ")
            gt_answers = gt_answers.replace("\t", " ")
            gt_answers = gt_answers.strip()
            gt_answers = self.processPunctuation(gt_answers)
            gt_answers = self.processDigitArticle(gt_answers)
            if has_word(answer, gt_answers):
                return 1
            else:
                return 0

    def evaluate_MRR(self, answer, gt_answers):
        """计算 MRR（Mean Reciprocal Rank）。

        在 gt_answers 列表中按顺序查找首个命中项，返回 1/(index+1)。
        未命中返回 0.0。

        参数:
            answer: 模型输出文本。
            gt_answers: 答案候选列表（字符串列表）。

        返回:
            float: MRR 得分。
        """
        answer = answer.replace("\n", " ")
        answer = answer.replace("\t", " ")
        answer = answer.strip()
        answer = self.processPunctuation(answer)
        answer = self.processDigitArticle(answer)
        if type(gt_answers) is str:
            gt_answers = [gt_answers]
        for i in range(len(gt_answers)):
            gt_answers[i] = gt_answers[i].replace("\n", " ")
            gt_answers[i] = gt_answers[i].replace("\t", " ")
            gt_answers[i] = gt_answers[i].strip()
            gt_answers[i] = self.processPunctuation(gt_answers[i])
            gt_answers[i] = self.processDigitArticle(gt_answers[i])
            if has_word(answer, gt_answers[i]):
                return 1 / (i + 1)
        return 0.0

    def processPunctuation(self, inText):
        """去除标点符号并规范化空格。"""
        outText = inText
        for p in self.punct:

            if (p + " " in inText or " " + p in inText):
                outText = outText.replace(p, "")
            else:
                outText = outText.replace(p, " ")
        outText = self.periodStrip.sub("", outText, re.UNICODE)
        return outText

    def processDigitArticle(self, inText):
        """将英文数字单词转为数字、去除冠词、展开缩略形式。"""
        outText = []
        tempText = inText.lower().split()
        for word in tempText:
            word = self.manualMap.setdefault(word, word)
            if word not in self.articles:
                outText.append(word)
            else:
                pass
        for wordId, word in enumerate(outText):
            if word in self.contractions:
                outText[wordId] = self.contractions[word]
        outText = " ".join(outText)
        return outText
