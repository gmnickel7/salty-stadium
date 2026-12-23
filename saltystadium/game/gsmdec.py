"""Pure-Python GSM 06.10 decoder (port of libgsm's fixed-point decoder; no C library needed)."""
MAXW, MINW = 32767, -32768
QLB = (3277, 11469, 21299, 32767)
FAC = (18431, 20479, 22527, 24575, 26623, 28671, 30719, 32767)
LAR_STEPS = ((0, -32, 13107), (0, -32, 13107), (4096, -16, 13107), (-5120, -16, 13107),
             (188, -8, 19223), (-3584, -8, 17476), (-682, -4, 31454), (-2288, -4, 29708))


def s16(x):
    x &= 0xFFFF
    return x - 0x10000 if x & 0x8000 else x


def add(a, b):
    t = a + b
    return MAXW if t > MAXW else MINW if t < MINW else t


def sub(a, b):
    t = a - b
    return MAXW if t >= MAXW else MINW if t <= MINW else t


def mult_r(a, b):
    return (a * b + 16384) >> 15


def asr(a, n):
    if n >= 16:
        return -(a < 0)
    if n <= -16:
        return 0
    if n < 0:
        return s16(a << -n)
    return a >> n


def asl(a, n):
    if n >= 16:
        return 0
    if n <= -16:
        return -(a < 0)
    if n < 0:
        return asr(a, -n)
    return s16(a << n)


class GsmDecoder:
    def __init__(self):
        self.dp0 = [0] * 280
        self.LARpp = [[0] * 8, [0] * 8]
        self.j = 0
        self.nrp = 40
        self.v = [0] * 9
        self.msr = 0

    def _rpe(self, xmaxc, Mc, xMc):
        exp = 0
        if xmaxc > 15:
            exp = (xmaxc >> 3) - 1
        mant = xmaxc - (exp << 3)
        if mant == 0:
            exp, mant = -4, 7
        else:
            while mant <= 7:
                mant = mant << 1 | 1
                exp -= 1
            mant -= 8
        t1 = FAC[mant]
        t2 = sub(6, exp)
        t3 = asl(1, sub(t2, 1))
        xMp = [asr(add(mult_r(t1, ((x << 1) - 7) << 12), t3), t2) for x in xMc]
        ep = [0] * 40
        for i in range(13):
            ep[Mc + 3 * i] = xMp[i]
        return ep

    def _ltp(self, Ncr, bcr, erp, base):
        dp = self.dp0
        Nr = self.nrp if Ncr < 40 or Ncr > 120 else Ncr
        self.nrp = Nr
        brp = QLB[bcr]
        for k in range(40):
            dp[base + k] = add(erp[k], mult_r(brp, dp[base + k - Nr]))
        for k in range(120):
            dp[base - 120 + k] = dp[base - 80 + k]

    @staticmethod
    def _rp(LARp):
        out = []
        for x in LARp:
            neg = x < 0
            t = (MAXW if x == MINW else -x) if neg else x
            t = t << 1 if t < 11059 else t + 11059 if t < 20070 else add(t >> 2, 26112)
            out.append(-t if neg else t)
        return out

    def _stsyn(self, rrp, wt, sr):
        v = self.v
        for w in wt:
            sri = w
            for i in range(7, -1, -1):
                t1, t2 = rrp[i], v[i]
                t2 = MAXW if (t1 == MINW and t2 == MINW) else s16((t1 * t2 + 16384) >> 15)
                sri = sub(sri, t2)
                t1 = MAXW if (t1 == MINW and sri == MINW) else s16((t1 * sri + 16384) >> 15)
                v[i + 1] = add(v[i], t1)
            v[0] = sri
            sr.append(sri)

    def frame(self, LARc, sub_frames):
        """LARc: 8 coded values; sub_frames: 4 x (Nc, bc, Mc, xmaxc, [13 xMc]). Returns 160 samples."""
        wt = []
        base = 120
        for Nc, bc, Mc, xmaxc, xMc in sub_frames:
            erp = self._rpe(xmaxc, Mc, xMc)
            self._ltp(Nc, bc, erp, base)
            wt += self.dp0[base:base + 40]
        cur = self.LARpp[self.j]
        self.j ^= 1
        prev = self.LARpp[self.j]
        for i, (b2, mic, inva) in enumerate(LAR_STEPS):
            t = s16(add(LARc[i], mic) << 10)
            t = sub(t, b2)
            t = mult_r(inva, t)
            cur[i] = add(t, t)
        sr = []
        sa = lambda x, n: x >> n
        segs = ((0, 13, [add(add(sa(a, 2), sa(b, 2)), sa(a, 1)) for a, b in zip(prev, cur)]),
                (13, 27, [add(sa(a, 1), sa(b, 1)) for a, b in zip(prev, cur)]),
                (27, 40, [add(add(sa(a, 2), sa(b, 2)), sa(b, 1)) for a, b in zip(prev, cur)]),
                (40, 160, list(cur)))
        for lo, hi, LARp in segs:
            self._stsyn(self._rp(LARp), wt[lo:hi], sr)
        out = []
        msr = self.msr
        for s in sr:
            msr = add(s, mult_r(msr, 28180))
            out.append(s16(add(msr, msr) & 0xFFF8))
        self.msr = msr
        return out
