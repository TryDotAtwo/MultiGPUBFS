import it.unimi.dsi.webgraph.BVGraph;
import it.unimi.dsi.webgraph.NodeIterator;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.Arrays;

class Sk2005 {
    static final int N = 50_636_154, E = 1_949_412_601;

    static class Writer implements AutoCloseable {
        final OutputStream out;
        final ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
        Writer(String path) throws IOException { out = Files.newOutputStream(Path.of(path)); }
        void flush() throws IOException { out.write(buf.array(), 0, buf.position()); buf.clear(); }
        void word(long x) throws IOException { if (!buf.hasRemaining()) flush(); buf.putLong(x); }
        public void close() throws IOException { flush(); out.close(); }
    }

    public static void main(String[] args) throws Exception {
        var graph = BVGraph.loadOffline("sk-2005");
        if (graph.numNodes() != N) throw new IOException("wrong dataset");
        int[] offset = new int[N + 1], dst = new int[E];
        NodeIterator rows = graph.nodeIterator();
        for (int i = 0; i < N; i++) {
            if (rows.nextInt() != i) throw new IOException("row order");
            int degree = rows.outdegree();
            offset[i + 1] = Math.addExact(offset[i], degree);
            if (degree > 0) System.arraycopy(rows.successorArray(), 0, dst, offset[i], degree);
        }
        if (offset[N] != E || rows.hasNext()) throw new IOException("arc count");
        // CPU distances from decoded input, before conversion to MGCSR.
        // First large reachable component in a fixed ID order. Never use GPU timings.
        int[] q = new int[N], dist = new int[N];
        int root = 0;
        long visits;
        for (int attempt = 0; ; attempt++) {
            if (attempt == 16) throw new IOException("no sufficiently large source");
            root = (int) ((long) attempt * N / 16);
            Arrays.fill(dist, -1);
            dist[root] = 0;
            q[0] = root;
            int count = 1;
            visits = 0;
            for (int head = 0; head < count; head++) {
                int u = q[head];
                visits += offset[u + 1] - offset[u];
                for (int j = offset[u]; j < offset[u + 1]; j++) {
                    int v = dst[j];
                    if (dist[v] < 0) {
                        dist[v] = dist[u] + 1;
                        q[count++] = v;
                    }
                }
            }
            if (count >= 35_874_412) break;
        }
        Files.writeString(Path.of("oracle.txt"), root + " " + visits);
        try (var w = new Writer("oracle.i32")) {
            for (int d : dist) {
                if (!w.buf.hasRemaining()) w.flush();
                w.buf.putInt(d);
            }
        }
        // Contiguous row intervals balanced by stored words, preserving every ID.
        int split = 0;
        while (2L * (offset[split] + split) < (long) E + N) split++;
        for (int rank = 0; rank < 2; rank++) {
            int lo = rank == 0 ? 0 : split, hi = rank == 0 ? split : N;
            try (var w = new Writer("dataset/rank-" + rank + ".mgcsr")) {
                w.out.write(new byte[]{'M','G','C','S','R','1',0,0});
                w.word(N);
                w.word(lo);
                w.word(hi);
                w.word(offset[hi] - offset[lo]);
                for (int i = lo; i <= hi; i++) w.word(offset[i] - offset[lo]);
                for (int i = offset[lo]; i < offset[hi]; i++) w.word(dst[i]);
            }
        }
    }
}
