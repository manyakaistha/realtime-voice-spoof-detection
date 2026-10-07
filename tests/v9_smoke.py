"""Offline smoke checks: tiny random WavLM, real codec round trips, no corpus training."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/v9'))
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WavLMConfig, WavLMModel
import model
import channel_cache


def test_model():
    torch.set_num_threads(2)
    config = WavLMConfig(hidden_size=64, num_hidden_layers=12, num_attention_heads=4,
                         intermediate_size=128, conv_dim=(32,32,32),
                         conv_stride=(20,10,2), conv_kernel=(10,3,3),
                         num_conv_pos_embedding_groups=8, mask_time_prob=0.0)
    wave = torch.randn(2,6400)*0.03 + 0.1
    normalized = model.normalize_ssl_wave(wave)
    assert torch.allclose(normalized.mean(-1), torch.zeros(2), atol=1e-5)
    assert torch.allclose(normalized.var(-1,unbiased=False),torch.ones(2),atol=2e-4)
    assert torch.isfinite(model.normalize_ssl_wave(torch.zeros(2,6400))).all()
    for variant in ('fusion','ssl'):
        with patch.object(model.WavLMModel, 'from_pretrained', side_effect=lambda *_: WavLMModel(config)):
            detector = model.DetectorV9(variant=variant)
        detector.ssl.head = torch.nn.Linear(128,1)
        detector.train()
        output = detector(wave)
        loss = model.training_loss(output,torch.tensor([0,1]))
        assert torch.isfinite(loss)
        loss.backward()
        final_grads = [p.grad for n,p in detector.named_parameters()
                       if 'layers.11.' in n and 'lora_B' in n]
        assert final_grads and any(g is not None and g.abs().sum()>0 for g in final_grads)
        snapshot = model.trainable_state(detector)
        model.load_trainable_state(detector,snapshot)
        print(f'{variant}: finite forward/backward; final-layer LoRA receives gradients')


def test_cache():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        train,dev=[],[]
        audio=np.sin(np.arange(16000)*2*np.pi*220/16000).astype('float32')*.05
        for split,attacks,frame in [('train',range(1,9),train),('dev',range(9,17),dev)]:
            for attack in [0,0,*attacks]:
                path=root/f'{split}_{len(frame)}.flac';sf.write(path,audio,16000)
                frame.append(dict(path=str(path),label=int(attack>0),attack_id=f'A{attack:02d}' if attack else '',
                                  partition=split,speaker_id=split,duration_sec=1,codec_id=''))
            pd.DataFrame(frame).to_csv(root/f'{split}.csv',index=False)
        # Local Homebrew FFmpeg lacks libspeex;
        # exercise all available encoders through real encode/decode operations.
        supported={k:v for k,v in channel_cache.CODECS.items() if k!='speex8'}
        with patch.dict(channel_cache.CODECS,supported,clear=True),patch.object(channel_cache,'DEV_CODECS',('mp3','opus8')):
            result=channel_cache.prepare_channel_cache(root/'train.csv',root/'dev.csv',root/'cache',fraction=1)
            rows=pd.read_csv(result[0],keep_default_na=False)
            assert rows.codec_variant.ne('').all()
            assert all(sf.info(p).samplerate==16000 for p in rows.codec_variant)
            assert all(set(pd.read_csv(p).partition)=={'dev'} for p in result[2])
            with patch.object(channel_cache,'convert_cached',side_effect=AssertionError('cache regenerated')):
                assert channel_cache.prepare_channel_cache(root/'train.csv',root/'dev.csv',root/'cache',fraction=1)==result
        print('Actual MP3/AAC/Opus round trips and completed-cache reuse passed')


def test_resume():
    import train
    class TinyDetector(torch.nn.Module):
        def __init__(self, variant='fusion'):
            super().__init__()
            self.variant=variant
            self.lora_B=torch.nn.Linear(1,1)
            self.head=torch.nn.Linear(1,1)
        def forward(self, wave):
            x=wave.mean(-1,keepdim=True)
            ssl=self.lora_B(x).squeeze(-1)
            spectral=self.head(x).squeeze(-1)
            return {'ssl':ssl,'spectral':spectral,'fused':(ssl+spectral)/2,'variant':self.variant}
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        for split, attacks in [('train',range(1,9)),('dev',range(9,17))]:
            rows=[]
            for a in [0,0,*attacks]:
                path=root/f'{split}_{len(rows)}.flac'
                sf.write(path,np.sin(np.arange(16000)*.1).astype('float32')*.1,16000)
                rows.append(dict(path=str(path),label=int(a>0),attack_id=f'A{a:02d}' if a else '',
                                 speaker_id=split,partition=split,duration_sec=1))
            pd.DataFrame(rows).to_csv(root/f'{split}.csv',index=False)
        args=['--train',str(root/'train.csv'),'--dev',str(root/'dev.csv'),
              '--checkpoint',str(root/'best.pth'),'--epochs','2','--no-wandb',
              '--channel-dev',str(root/'dev.csv')]
        original=train.train_one_epoch
        def interrupted(*a,**kw):
            if a[-1]==2:
                raise InterruptedError('synthetic session interruption')
            return original(*a,**kw)
        with patch.object(train,'DetectorV9',TinyDetector),patch.object(train,'NUM_WORKERS',0),patch.object(train,'choose_device',lambda:torch.device('cpu')):
            with patch.object(train,'train_one_epoch',interrupted):
                try: train.main(args)
                except InterruptedError: pass
                else: raise AssertionError('did not simulate interruption')
            state=torch.load(root/'last_training_state.pth',weights_only=False)
            assert state['epoch']==1 and state['planned_epochs']==2
            train.main(args+['--resume',str(root/'last_training_state.pth')])
            restored=torch.load(root/'last_training_state.pth',weights_only=False)
            assert restored['epoch']==2 and len(restored['history'])==2
            assert (root/'best.pth').is_file()
        print('Epoch-boundary interruption/resume and best-checkpoint restoration passed')


if __name__=='__main__':
    test_model()
    test_cache()
    test_resume()
