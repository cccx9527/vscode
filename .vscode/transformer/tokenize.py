import sentencepiece as spm
def train(input_file,vocab_size,model_name,model_type,character_coverage):
    #input_file:原始语料文件路径
    #vocab_size:词表大小
    #model_name:模型前缀名
    #model_type:模型类型
    #character_coverage:覆盖的字符比例
    input_argument=(
        "--input=%s "
        "--model_prefix=%s "
        "--vocab_size=%s "
        "--model_type=%s "
        "--character_coverage=%s"
        '--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 '
    )
    cmd=input_argument % (input_file,model_name,vocab_size,model_type,character_coverage)
    #开始训练：在当前目录下生成<model_name>.model和<model_name>.vocab两个文件
    spm.SentencePieceTrainer.Train(cmd)
def run():
    #====英文分词器配置=====
    en_input="transformer/corpus.en"
    en_vocab_size=32000
    en_model_name="eng"
    en_model_type="bpe"
    en_character_coverage=1.0
    train(en_input,en_vocab_size,en_model_name,en_model_type,en_character_coverage)
#====中文分词器配置=====
    ch_input="transformer/corpus.ch"
    ch_vocab_size=32000
    ch_model_name="chn"
    ch_model_type="bpe"
    ch_character_coverage=0.995
    train(ch_input,ch_vocab_size,ch_model_name,ch_model_type,ch_character_coverage)

def test():
    #加载并调用已训练好的模型进行编码/解码的示例
    sp = spm.SentencePieceProcessor()
    text="我是一条狗"
    #加载中文模型
    sp.load("./chn.model")
    #编码为子词片段（字符串），如果是BPE模型，输出可能是['▁我', '是', '一', '条', '狗']
    print(sp.EncodeAsPieces(text))
    #编码为id（整数序列），如果是BPE模型，输出可能是[5, 6, 7, 8, 9]
    print(sp.EncodeAsIds(text))

    #示例：给定一串id，解码回文本
    a = [12907,277,7419,7318,18384,28724]
    print(sp.DecodeIds(a))  #输出：我是一条狗

if __name__=="__main__":
   #run()
   test() #训练完后，取消注释以做一次快速功能验证