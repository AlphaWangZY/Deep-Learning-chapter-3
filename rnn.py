import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = weight_shape[1]
        fan_out = weight_shape[0]
        w_bound = np.sqrt(6.0 / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        m.bias.data.fill_(0)
        # print("inital linear weight")


class word_embedding(nn.Module):
    def __init__(self, vocab_length, embedding_dim):
        super(word_embedding, self).__init__()
        w_embeding_random_intial = np.random.uniform(
            -1, 1, size=(vocab_length, embedding_dim)
        )
        self.word_embedding = nn.Embedding(vocab_length, embedding_dim)
        # PyTorch 2.x 要求 embedding weight 必须是 float 类型
        self.word_embedding.weight.data.copy_(
            torch.from_numpy(w_embeding_random_intial).float()
        )

    def forward(self, input_sentence):
        sen_embed = self.word_embedding(input_sentence)
        return sen_embed


class RNN_model(nn.Module):
    # 增加 rnn_type 参数，默认使用 LSTM
    def __init__(
        self,
        batch_sz,
        vocab_len,
        word_embedding,
        embedding_dim,
        lstm_hidden_dim,
        rnn_type="LSTM",
    ):
        super(RNN_model, self).__init__()
        self.word_embedding_lookup = word_embedding
        self.batch_size = batch_sz
        self.vocab_length = vocab_len
        self.word_embedding_dim = embedding_dim
        self.lstm_dim = lstm_hidden_dim
        self.rnn_type = rnn_type.upper()

        # ==========================================
        # 补全1：定义 RNN 层，支持 LSTM 和 GRU 切换
        # PyTorch 中如果不显式传入 h_0 和 c_0，默认全为 0
        # ==========================================
        if self.rnn_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=lstm_hidden_dim,
                num_layers=2,
                batch_first=True,
            )
        elif self.rnn_type == "GRU":
            self.rnn = nn.GRU(
                input_size=embedding_dim,
                hidden_size=lstm_hidden_dim,
                num_layers=2,
                batch_first=True,
            )
        else:
            raise ValueError("rnn_type 必须是 'LSTM' 或 'GRU'")
        # ==========================================

        self.fc = nn.Linear(lstm_hidden_dim, vocab_len)
        self.apply(weights_init)
        # PyTorch 2.x 建议显式声明 dim
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, sentence, is_test=False):
        # 此时 sentence 的形状为 (batch_size, seq_len)
        batch_input = self.word_embedding_lookup(sentence)
        # batch_input 形状: (batch_size, seq_len, embedding_dim)

        if self.rnn_type == "LSTM":
            output, (h_n, c_n) = self.rnn(batch_input)
        else:
            output, h_n = self.rnn(batch_input)
        # output 形状: (batch_size, seq_len, lstm_hidden_dim)

        # 为了通过全连接层，将 batch 和 seq_len 维度展平
        batch_size, seq_len, _ = output.size()
        out = output.contiguous().view(batch_size * seq_len, self.lstm_dim)

        out = F.relu(self.fc(out))
        out = self.softmax(out)
        # out 形状: (batch_size * seq_len, vocab_len)

        if is_test:
            # 测试生成阶段 batch_size 始终为 1，取序列的最后一步预测结果
            prediction = out[-1, :].view(1, -1)
            return prediction
        else:
            return out
