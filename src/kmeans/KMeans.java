import java.io.*;
import java.net.URI;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class KMeans {

    public static class KMapper extends Mapper<LongWritable, Text, Text, Text> {
        private List<double[]> centroids = new ArrayList<>();

        @Override
        protected void setup(Context context) throws IOException {
            URI[] cacheFiles = context.getCacheFiles();
            if (cacheFiles != null && cacheFiles.length > 0) {
                BufferedReader reader = new BufferedReader(new FileReader("centroids.txt"));
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.trim().isEmpty()) continue;
                    String[] tokens = line.trim().split(",");
                    double[] c = new double[tokens.length];
                    for (int i = 0; i < tokens.length; i++) {
                        c[i] = Double.parseDouble(tokens[i]);
                    }
                    centroids.add(c);
                }
                reader.close();
            }
        }

        @Override
        public void map(LongWritable key, Text value, Context context) throws IOException, InterruptedException {
            String line = value.toString().trim();
            if (line.isEmpty()) return;

            String[] tokens = line.split(",");
            double[] point = new double[tokens.length];
            for (int i = 0; i < tokens.length; i++) {
                point[i] = Double.parseDouble(tokens[i]);
            }

            int nearestIndex = -1;
            double minDistance = Double.MAX_VALUE;

            for (int i = 0; i < centroids.size(); i++) {
                double dist = 0;
                double[] c = centroids.get(i);
                int len = Math.min(point.length, c.length);
                for (int j = 0; j < len; j++) {
                    dist += Math.pow(point[j] - c[j], 2);
                }
                if (dist < minDistance) {
                    minDistance = dist;
                    nearestIndex = i;
                }
            }

            context.write(new Text(String.valueOf(nearestIndex)), value);
        }
    }

    public static class KReducer extends Reducer<Text, Text, Text, Text> {
        @Override
        public void reduce(Text key, Iterable<Text> values, Context context) throws IOException, InterruptedException {
            double[] sum = null;
            int count = 0;

            for (Text val : values) {
                String[] tokens = val.toString().trim().split(",");
                if (sum == null) {
                    sum = new double[tokens.length];
                }
                for (int i = 0; i < tokens.length; i++) {
                    sum[i] += Double.parseDouble(tokens[i]);
                }
                count++;
            }

            StringBuilder newCentroid = new StringBuilder();
            for (int i = 0; i < sum.length; i++) {
                newCentroid.append(sum[i] / count);
                if (i < sum.length - 1) newCentroid.append(",");
            }

            context.write(null, new Text(newCentroid.toString()));
        }
    }

    // --- Helper function to measure shift between centroid iterations ---
    private static double calculateCentroidShift(FileSystem fs, Path oldPath, Path newPath) throws IOException {
        List<double[]> oldList = readCentroidsFromPath(fs, oldPath);
        List<double[]> newList = readCentroidsFromPath(fs, newPath);

        double totalShift = 0.0;
        for (int i = 0; i < Math.min(oldList.size(), newList.size()); i++) {
            double[] c1 = oldList.get(i);
            double[] c2 = newList.get(i);
            double dist = 0.0;
            for (int j = 0; j < Math.min(c1.length, c2.length); j++) {
                dist += Math.pow(c1[j] - c2[j], 2);
            }
            totalShift += Math.sqrt(dist);
        }
        return totalShift;
    }

    private static List<double[]> readCentroidsFromPath(FileSystem fs, Path path) throws IOException {
        List<double[]> list = new ArrayList<>();
        BufferedReader br = new BufferedReader(new InputStreamReader(fs.open(path)));
        String line;
        while ((line = br.readLine()) != null) {
            if (line.trim().isEmpty()) continue;
            String[] tokens = line.trim().split(",");
            double[] c = new double[tokens.length];
            for (int i = 0; i < tokens.length; i++) {
                c[i] = Double.parseDouble(tokens[i]);
            }
            list.add(c);
        }
        br.close();
        return list;
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        FileSystem fs = FileSystem.get(new URI("hdfs://localhost:9000"), conf);

        Path inputPath = new Path(args[0]);
        Path currentCentroidPath = new Path("hdfs://localhost:9000/kmeans/input/centroids.txt");

        int maxIterations = 10;
        double threshold = 0.001; // Convergence tolerance
        int iteration = 1;

        while (iteration <= maxIterations) {
            System.out.println("\n========== RUNNING K-MEANS ITERATION " + iteration + " ==========");
            
            Path outputPath = new Path("hdfs://localhost:9000/kmeans/output_iter_" + iteration);
            if (fs.exists(outputPath)) {
                fs.delete(outputPath, true);
            }

            Job job = Job.getInstance(conf, "KMeans Iteration " + iteration);
            job.setJarByClass(KMeans.class);
            job.setMapperClass(KMapper.class);
            job.setReducerClass(KReducer.class);

            job.setOutputKeyClass(Text.class);
            job.setOutputValueClass(Text.class);

            // Pass current centroid file via DistributedCache
            job.addCacheFile(new URI(currentCentroidPath.toString() + "#centroids.txt"));

            FileInputFormat.addInputPath(job, inputPath);
            FileOutputFormat.setOutputPath(job, outputPath);

            boolean success = job.waitForCompletion(true);
            if (!success) {
                System.err.println("Job failed at iteration " + iteration);
                System.exit(1);
            }

            Path nextCentroidPath = new Path(outputPath, "part-r-00000");
            
            // Check shift between iterations
            double shift = calculateCentroidShift(fs, currentCentroidPath, nextCentroidPath);
            System.out.println("Iteration " + iteration + " Centroid Shift: " + shift);

            if (shift < threshold) {
                System.out.println("🎉 CONVERGENCE REACHED AT ITERATION " + iteration + " (Shift < " + threshold + ")!");
                break;
            }

            // Update centroid path for next iteration loop
            currentCentroidPath = nextCentroidPath;
            iteration++;
        }
    }
}
