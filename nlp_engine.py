"""
nlp_engine.py
─────────────────────────────────────────────────────────
NLP Engine untuk Chatbot 4 Pilar Kebangsaan
Algoritma: TF-IDF (unigram+bigram) + BM25 Okapi + Pilar Boost
Preprocessing: Sastrawi Stemmer + Stopword Remover
─────────────────────────────────────────────────────────
"""

import re
import json
import time
import pickle
import os
import numpy as np
from pathlib import Path

# ── Lazy-import berat (hanya load sekali) ────────────────────────────────────
_stemmer = None
_sw_remover = None
_STOPWORDS = None

def _get_sastrawi():
    global _stemmer, _sw_remover, _STOPWORDS
    if _stemmer is None:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        _stemmer    = StemmerFactory().create_stemmer()
        _sw_factory = StopWordRemoverFactory()
        _sw_remover = _sw_factory.create_stop_word_remover()
        _STOPWORDS  = set(_sw_factory.get_stop_words())
        # Tambah stopword kustom: kata tanya tidak diskriminatif
        _STOPWORDS.update({
            'bagaimana','apa','mengapa','apakah','jelaskan','sebutkan',
            'uraikan','berikan','ceritakan','gambarkan','bagaimanakah',
            'manakah','siapakah','dimanakah','kapankah','apakah',
            'dapatkah','bisakah','mohon','tolong','coba',
        })
    return _stemmer, _sw_remover, _STOPWORDS


# ── Kamus normalisasi slang ────────────────────────────────────────────────────
NORMALISASI = {
    'yg':'yang','dgn':'dengan','tsb':'tersebut','utk':'untuk',
    'krn':'karena','tdk':'tidak','sdh':'sudah','blm':'belum',
    'hrs':'harus','bs':'bisa','pd':'pada','dr':'dari',
    'dlm':'dalam','dg':'dengan','klo':'kalau','kl':'kalau',
    'sy':'saya','gw':'saya','gua':'saya','lo':'kamu','lu':'kamu',
    'gmn':'bagaimana','gimana':'bagaimana','knp':'mengapa',
    'ga':'tidak','gak':'tidak','ngga':'tidak','nggak':'tidak',
    'brp':'berapa','jg':'juga','uud':'undang undang dasar',
    'uud45':'undang undang dasar','nkri':'negara kesatuan republik indonesia',
    'bti':'bhinneka tunggal ika','bhineka':'bhinneka',
    '4 pilar':'empat pilar','empat pilar':'empat pilar',
}

# ── Keyword per pilar (untuk deteksi konteks) ─────────────────────────────────
PILAR_KEYWORDS = {
    'Pancasila': {
        'pancasila','sila','garuda','ideologi','butir','bintang','rantai',
        'beringin','banteng','padi','kapas','ketuhanan','kemanusiaan',
        'persatuan','kerakyatan','keadilan','dasar negara','pembukaan',
        'soekarno','yamin','philosophische','weltanschauung',
    },
    'UUD 1945': {
        'uud','konstitusi','pasal','amandemen','mpr','dpr','dpd',
        'presiden','mahkamah','bpk','hak','kewajiban','peraturan',
        'alinea','lembaga','pemerintah','undang','dasar','konstitusional',
    },
    'NKRI': {
        'nkri','negara kesatuan','republik','wilayah','provinsi','otonomi',
        'bela negara','ketahanan','pertahanan','keamanan','kedaulatan',
        'perbatasan','pulau','maritim','wawasan nusantara','integritas',
        'nasionalisme','patriotisme',
    },
    'Bhinneka Tunggal Ika': {
        'bhinneka','tunggal','ika','keberagaman','toleransi','suku','agama',
        'ras','budaya','bahasa','adat','multikultur','pluralisme','kerukunan',
        'diskriminasi','gotong royong','semboyan','mpu tantular','sutasoma',
        'bhineka','kebhinnekaan',
    },
    'Integrasi 4 Pilar': {
        'integrasi','empat pilar','sosialisasi','implementasi','penerapan',
        'keterkaitan','hubungan','kaitan','evaluasi','generasi','pemuda',
        'digital','media sosial','terpadu','gabungan','sinergis',
    },
}

PILAR_COLORS = {
    'Pancasila':           '#E53935',
    'UUD 1945':            '#1E88E5',
    'NKRI':                '#43A047',
    'Bhinneka Tunggal Ika':'#FB8C00',
    'Integrasi 4 Pilar':   '#8E24AA',
}

PILAR_ICONS = {
    'Pancasila':           '🦅',
    'UUD 1945':            '📜',
    'NKRI':                '🗺️',
    'Bhinneka Tunggal Ika':'🌸',
    'Integrasi 4 Pilar':   '🔗',
}

# ═════════════════════════════════════════════════════════════════════════════
# Preprocessing
# ═════════════════════════════════════════════════════════════════════════════

def _normalisasi(text: str) -> str:
    words, result, i = text.split(), [], 0
    while i < len(words):
        if i + 1 < len(words):
            bigram = words[i] + ' ' + words[i+1]
            if bigram in NORMALISASI:
                result.append(NORMALISASI[bigram]); i += 2; continue
        result.append(NORMALISASI.get(words[i], words[i])); i += 1
    return ' '.join(result)

def preprocess(text: str, use_stem: bool = True) -> str:
    stemmer, sw_remover, _ = _get_sastrawi()
    text = text.lower().strip()
    text = _normalisasi(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = sw_remover.remove(text)
    if use_stem:
        text = stemmer.stem(text)
    return re.sub(r'\s+', ' ', text).strip()

def detect_pilar(query_raw: str) -> str | None:
    q = query_raw.lower()
    scores = {p: sum(1 for kw in kws if kw in q) for p, kws in PILAR_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


# ═════════════════════════════════════════════════════════════════════════════
# Index builder
# ═════════════════════════════════════════════════════════════════════════════

class ChatbotEngine:
    """Engine utama chatbot. Build index sekali, query berkali-kali."""

    # Bobot skor gabungan (sudah dioptimalkan)
    W_TFIDF   = 0.55
    W_BM25    = 0.15
    W_PILAR   = 0.25
    W_KEYWORD = 0.05

    THRESHOLD_HIGH = 0.18
    THRESHOLD_MED  = 0.08
    THRESHOLD_LOW  = 0.04

    CACHE_PATH = Path(__file__).parent / 'data' / 'engine_cache.pkl'

    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.ready = False

    def build(self, force_rebuild: bool = False) -> dict:
        """Build atau load cache. Return progress info."""
        if not force_rebuild and self.CACHE_PATH.exists():
            return self._load_cache()
        return self._build_index()

    def _build_index(self) -> dict:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from rank_bm25 import BM25Okapi

        t0 = time.time()

        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        self.dataset        = dataset
        self.pertanyaan_raw = [d['Pertanyaan'] for d in dataset]
        self.jawaban_raw    = [d['Jawaban']    for d in dataset]
        self.pilar_list     = [d['Pilar']      for d in dataset]
        self.kategori_list  = [d['Kategori']   for d in dataset]
        self.no_list        = [d.get('No', i+1) for i, d in enumerate(dataset)]

        # Preprocessing pertanyaan (stem)
        self.pertanyaan_proc = [preprocess(q, use_stem=True) for q in self.pertanyaan_raw]
        # Preprocessing tanpa stem (hybrid vocab)
        self.pertanyaan_nostem = [preprocess(q, use_stem=False) for q in self.pertanyaan_raw]

        pilar_proc = [preprocess(p, use_stem=False) for p in self.pilar_list]
        kat_proc   = [preprocess(k, use_stem=False) for k in self.kategori_list]

        # Augmented corpus: pilar + kategori + pertanyaan
        self.corpus_aug = [
            f"{pilar_proc[i]} {kat_proc[i]} {self.pertanyaan_proc[i]}"
            for i in range(len(dataset))
        ]
        # Corpus tanpa stem (untuk hybrid)
        self.corpus_nostem = [
            f"{pilar_proc[i]} {kat_proc[i]} {self.pertanyaan_nostem[i]}"
            for i in range(len(dataset))
        ]

        # TF-IDF (stem)
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_df=0.95,
            sublinear_tf=True, analyzer='word',
            token_pattern=r'(?u)\b\w+\b',
        )
        self.tfidf_matrix = self.tfidf.fit_transform(self.corpus_aug)

        # TF-IDF (no-stem) — hybrid channel
        self.tfidf_ns = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_df=0.95,
            sublinear_tf=True, analyzer='word',
            token_pattern=r'(?u)\b\w+\b',
        )
        self.tfidf_ns_matrix = self.tfidf_ns.fit_transform(self.corpus_nostem)

        # BM25
        tokenized = [doc.split() for doc in self.corpus_aug]
        self.bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

        elapsed = time.time() - t0
        self.ready = True
        self._save_cache()
        return {'status': 'built', 'n_docs': len(dataset), 'elapsed': round(elapsed, 1)}

    def _save_cache(self):
        bundle = {k: v for k, v in self.__dict__.items() if k != 'dataset_path'}
        with open(self.CACHE_PATH, 'wb') as f:
            pickle.dump(bundle, f)

    def _load_cache(self) -> dict:
        with open(self.CACHE_PATH, 'rb') as f:
            bundle = pickle.load(f)
        self.__dict__.update(bundle)
        self.ready = True
        return {'status': 'cached', 'n_docs': len(self.pertanyaan_raw)}

    # ── Query ────────────────────────────────────────────────────────────────

    def query(self, user_input: str, top_k: int = 5) -> dict:
        """
        Cari jawaban terbaik. Return dict hasil + metadata.
        """
        if not self.ready:
            raise RuntimeError("Engine belum di-build. Panggil .build() dulu.")

        from sklearn.metrics.pairwise import cosine_similarity

        q_proc   = preprocess(user_input, use_stem=True)
        q_nostem = preprocess(user_input, use_stem=False)
        pilar_det = detect_pilar(user_input)

        if not q_proc.strip():
            return self._empty_result()

        # Augmented query
        pilar_str = preprocess(pilar_det or '', use_stem=False)
        q_aug      = f"{pilar_str} {q_proc}"
        q_aug_ns   = f"{pilar_str} {q_nostem}"

        # TF-IDF cosine (stem)
        qv  = self.tfidf.transform([q_aug])
        cos = cosine_similarity(qv, self.tfidf_matrix).flatten()

        # TF-IDF cosine (no-stem) — hybrid
        qv_ns  = self.tfidf_ns.transform([q_aug_ns])
        cos_ns = cosine_similarity(qv_ns, self.tfidf_ns_matrix).flatten()

        # Hybrid TF-IDF
        cos_hybrid = 0.8 * cos + 0.2 * cos_ns

        # BM25
        bm25_raw = np.array(self.bm25.get_scores(q_aug.split()))
        bm_max   = bm25_raw.max()
        bm25_sc  = bm25_raw / bm_max if bm_max > 0 else bm25_raw

        # Pilar boost
        pilar_boost = np.array([
            1.0 if (pilar_det and p == pilar_det) else 0.0
            for p in self.pilar_list
        ])

        # Keyword overlap (Jaccard)
        q_words = set(q_proc.split())
        kw_boost = np.array([
            len(q_words & set(p.split())) / max(len(q_words | set(p.split())), 1)
            for p in self.pertanyaan_proc
        ])

        # Skor final
        final = (
            self.W_TFIDF   * cos_hybrid +
            self.W_BM25    * bm25_sc    +
            self.W_PILAR   * pilar_boost +
            self.W_KEYWORD * kw_boost
        )

        top_idx = np.argsort(final)[::-1][:top_k]
        best    = top_idx[0]
        score   = float(final[best])

        # Confidence label
        if score >= self.THRESHOLD_HIGH:   label = 'Tinggi'
        elif score >= self.THRESHOLD_MED:  label = 'Sedang'
        elif score >= self.THRESHOLD_LOW:  label = 'Rendah'
        else:                               label = 'Tidak Relevan'

        candidates = [
            {
                'rank'       : r + 1,
                'index'      : int(top_idx[r]),
                'no'         : self.no_list[top_idx[r]],
                'score'      : round(float(final[top_idx[r]]), 4),
                'pilar'      : self.pilar_list[top_idx[r]],
                'kategori'   : self.kategori_list[top_idx[r]],
                'pertanyaan' : self.pertanyaan_raw[top_idx[r]],
                'jawaban'    : self.jawaban_raw[top_idx[r]],
            }
            for r in range(min(top_k, len(top_idx)))
        ]

        return {
            'jawaban'           : self.jawaban_raw[best],
            'pertanyaan_match'  : self.pertanyaan_raw[best],
            'pilar'             : self.pilar_list[best],
            'kategori'          : self.kategori_list[best],
            'no'                : self.no_list[best],
            'score'             : round(score, 4),
            'confidence'        : label,
            'pilar_detected'    : pilar_det,
            'query_processed'   : q_proc,
            'candidates'        : candidates,
            'is_relevant'       : label != 'Tidak Relevan',
        }

    def _empty_result(self) -> dict:
        return {
            'jawaban'          : 'Maaf, pertanyaan tidak dapat diproses. Coba tulis ulang.',
            'pertanyaan_match' : '-', 'pilar': '-', 'kategori': '-',
            'no': 0, 'score': 0.0, 'confidence': 'Gagal',
            'pilar_detected': None, 'query_processed': '',
            'candidates': [], 'is_relevant': False,
        }

    def stats(self) -> dict:
        """Statistik dataset."""
        from collections import Counter
        return {
            'total'    : len(self.pertanyaan_raw),
            'per_pilar': dict(Counter(self.pilar_list)),
            'kategori' : len(set(self.kategori_list)),
            'vocab_size': len(self.tfidf.vocabulary_),
        }
