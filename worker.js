// 워커: 음성 인식(Whisper)과 문장 임베딩 모델을 이 기기 안에서(WASM) 실행한다.
// 음성과 글은 어디로도 전송되지 않는다.
// 라이브러리는 외부 서버가 아니라 앱 안(vendor 폴더)에 넣어둔 파일을 쓴다.
import { AutoProcessor, AutoTokenizer, WhisperForConditionalGeneration, pipeline, env } from './vendor/transformers-3.8.1/transformers.min.js';

env.allowLocalModels = false;   // 모델은 Hugging Face에서 한 번 받아 브라우저 캐시에 저장
env.backends.onnx.wasm.wasmPaths = new URL('./vendor/transformers-3.8.1/', self.location.href).href;

const EMBED_MODEL = 'Xenova/multilingual-e5-small';   // 문장 뜻을 벡터로 바꾸는 모델
const EMBED_PREFIX = 'query: ';                        // 이 모델이 학습 때 쓴 머리말. 붙여야 구분이 잘 된다
const SR = 16000;
const CHUNK = 28 * SR;          // Whisper는 한 번에 30초까지 들으므로, 긴 녹음은 28초 안쪽 조용한 곳에서 자른다
const PROMPT_TOKENS = 200;      // 힌트(앞서 쓴 일기)는 Whisper가 허용하는 길이(약 220토큰) 안에서 끝부분만 쓴다

let processor = null, tokenizer = null, asr = null, embedder = null, START = null, PREV = null;
let chain = Promise.resolve();  // 요청이 겹쳐도 순서대로 처리

function progressReporter(stage) {
  const files = new Map();
  let last = -1;
  return p => {
    if (p.status !== 'progress' || !p.total) return;
    files.set(p.file, [p.loaded, p.total]);
    let loaded = 0, total = 0;
    for (const [l, t] of files.values()) { loaded += l; total += t; }
    const percent = Math.floor((loaded / total) * 100);
    if (percent !== last) { last = percent; postMessage({ type: 'progress', stage, percent }); }
  };
}

const errText = e => String(e && e.message || e);

async function load(model) {
  try {
    const progress_callback = progressReporter('음성 인식 모델');
    processor = await AutoProcessor.from_pretrained(model, { progress_callback });
    tokenizer = await AutoTokenizer.from_pretrained(model, { progress_callback });
    // 큰 모델(large-v3-turbo)은 4비트(q4)로 줄여야 폰에서 감당할 크기(약 760MB)가 된다. 나머지는 8비트(q8).
    const dtype = /large/.test(model) ? 'q4' : 'q8';
    asr = await WhisperForConditionalGeneration.from_pretrained(model, { dtype, device: 'wasm', progress_callback });
    const id = t => tokenizer.model.tokens_to_ids.get(t);
    START = [id('<|startoftranscript|>'), id('<|ko|>'), id('<|transcribe|>'), id('<|notimestamps|>')];
    PREV = id('<|startofprev|>');
  } catch (e) { postMessage({ type: 'loadError', message: errText(e) }); return; }
  try {
    embedder = await pipeline('feature-extraction', EMBED_MODEL, {
      dtype: 'q8', device: 'wasm', progress_callback: progressReporter('문단 판단 모델'),
    });
  } catch { embedder = null; }   // 없어도 받아쓰기는 되게 한다
  postMessage({ type: 'ready', embed: !!embedder });
}

// 긴 녹음을 Whisper가 한 번에 듣는 길이(30초) 안으로 자른다. 말이 끊기지 않게 자를 위치 근처에서 가장 조용한 곳을 고른다.
function split(audio) {
  const parts = [];
  let start = 0;
  while (audio.length - start > CHUNK) {
    let cut = start + CHUNK, best = Infinity;
    for (let p = start + CHUNK - 6 * SR; p < start + CHUNK - 0.1 * SR; p += 0.05 * SR) {   // 마지막 6초 안에서 찾음
      let e = 0; for (let i = p; i < p + 0.1 * SR; i++) e += audio[i] * audio[i];
      if (e < best) { best = e; cut = Math.floor(p + 0.05 * SR); }
    }
    parts.push(audio.subarray(start, cut)); start = cut;
  }
  parts.push(audio.subarray(start));
  return parts.filter(p => p.length > 0.3 * SR);
}

// prompt: 앞서 쓴 일기와 자주 쓰는 낱말. Whisper는 "앞 문장"을 보고 다음 말을 이어 받아쓰도록 학습돼서,
// 이 글을 앞 문장 자리에 넣어 주면 이름·고유명사(호우섬, 도조 등)를 그 글자대로 적을 가능성이 높아진다.
async function run(audio, prompt = '') {
  if (!asr) throw new Error('모델이 준비되지 않았어요');
  const texts = [];
  for (const part of split(audio)) {
    const ctx = [prompt, ...texts].join(' ').trim();     // 앞 조각에서 받아쓴 말도 다음 조각의 힌트로 이어 줌
    const promptIds = ctx ? [PREV, ...tokenizer.encode(' ' + ctx, { add_special_tokens: false }).slice(-PROMPT_TOKENS)] : [];
    const init = [...promptIds, ...START];
    const { input_features } = await processor(part);
    const out = await asr.generate({ inputs: input_features, decoder_input_ids: init, max_new_tokens: 200 });
    const ids = Array.from(out.tolist()[0]).slice(init.length).map(Number);
    texts.push(tokenizer.decode(ids, { skip_special_tokens: true }).trim());
  }
  return texts.join(' ').trim();
}

// texts[0]과 나머지 각각의 코사인 유사도. 벡터를 길이 1로 정규화했으므로 내적이 곧 코사인이다.
async function similar(texts) {
  if (!embedder) throw new Error('문단 판단 모델이 없어요');
  const v = (await embedder(texts.map(t => EMBED_PREFIX + t), { pooling: 'mean', normalize: true })).tolist();
  return v.slice(1).map(x => x.reduce((sum, xi, i) => sum + xi * v[0][i], 0));
}

self.onmessage = ({ data }) => {
  chain = chain.then(async () => {
    if (data.type === 'load') { await load(data.model); return; }
    try {
      const value = data.type === 'run' ? await run(data.audio, data.prompt) : await similar(data.texts);
      postMessage({ type: 'result', id: data.id, value });
    } catch (e) { postMessage({ type: 'error', id: data.id, message: errText(e) }); }
  });
};
