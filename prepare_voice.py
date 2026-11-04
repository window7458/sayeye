"""Cache clock prefixes in the same Microsoft SunHi voice as the base cautions."""
import asyncio,json,ssl,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CLOCKS={9:'아홉',10:'열',11:'열한',12:'열두',1:'한',2:'두',3:'세'}
async def main():
    import edge_tts
    edge_tts.communicate._SSL_CTX=ssl.create_default_context()
    dest=ROOT/'assets/voice'
    object_mp3=dest/'object.mp3'
    if not object_mp3.exists():
        await edge_tts.Communicate('물체에 유의하세요.',voice='ko-KR-SunHiNeural').save(str(object_mp3))
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(object_mp3),'-ar','48000','-ac','1',str(dest/'object.wav')],check=True)
    texts=json.loads((dest/'texts.json').read_text());texts['object']='물체에 유의하세요.'
    (dest/'texts.json').write_text(json.dumps(texts,ensure_ascii=False,indent=2))
    for hour,word in CLOCKS.items():
        key=f'clock_{hour}';text=f'{word} 시 방향.'
        if not (dest/f'{key}.mp3').exists():
            await edge_tts.Communicate(text,voice='ko-KR-SunHiNeural').save(str(dest/f'{key}.mp3'))
        if not (dest/f'{key}.wav').exists():
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(dest/f'{key}.mp3'),'-ar','48000','-ac','1',str(dest/f'{key}.wav')],check=True)
        print(key,flush=True)
    (dest/'clock_texts.json').write_text(json.dumps({str(h):f'{h}시 방향' for h in CLOCKS},ensure_ascii=False,indent=2))
if __name__=='__main__':asyncio.run(main())
