// NsfwJS-API: 对 NSFWJS 进行封装，以提供 API。
// 三个内置模型 MobileNetV2 / MobileNetV2Mid / InceptionV3，五类
// Drawing / Hentai / Neutral / Porn / Sexy。
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	ort "github.com/yalue/onnxruntime_go"
	_ "golang.org/x/image/webp"
)

var classes = []string{"drawing", "hentai", "neutral", "porn", "sexy"}
var classNames = []string{"Drawing", "Hentai", "Neutral", "Porn", "Sexy"}

type modelDef struct {
	Name string
	File string
	Size int
}

var modelDefs = []modelDef{
	{"MobileNetV2", "mobilenet_v2.onnx", 224},
	{"MobileNetV2Mid", "mobilenet_v2_mid.onnx", 224},
	{"InceptionV3", "inception_v3.onnx", 299},
}

type model struct {
	def     modelDef
	session *ort.DynamicAdvancedSession
	mu      sync.Mutex
}

var (
	models       = map[string]*model{}
	defaultModel string
	apiKey       = os.Getenv("API_KEY")
)

func findModel(name string) (*model, error) {
	if name == "" {
		name = defaultModel
	}
	for k, m := range models {
		if strings.EqualFold(k, name) {
			return m, nil
		}
	}
	return nil, fmt.Errorf("unknown model %q, available: MobileNetV2, MobileNetV2Mid, InceptionV3", name)
}

// infer 对应 NSFWJS.infer：归一化 /255，双线性缩放（alignCorners），返回五类概率
func (m *model) infer(img image.Image) ([]float64, error) {
	size := m.def.Size
	b := img.Bounds()
	// NHWC 输入 [1,size,size,3]
	input := make([]float32, size*size*3)
	for y := 0; y < size; y++ {
		sy := float64(b.Min.Y)
		if size > 1 {
			sy += float64(y) * float64(b.Dy()-1) / float64(size-1)
		}
		y0 := int(sy)
		y1 := y0 + 1
		if y1 >= b.Max.Y {
			y1 = b.Max.Y - 1
		}
		fy := sy - float64(y0)
		for x := 0; x < size; x++ {
			sx := float64(b.Min.X)
			if size > 1 {
				sx += float64(x) * float64(b.Dx()-1) / float64(size-1)
			}
			x0 := int(sx)
			x1 := x0 + 1
			if x1 >= b.Max.X {
				x1 = b.Max.X - 1
			}
			fx := sx - float64(x0)
			for c := 0; c < 3; c++ {
				get := func(px, py int) float64 {
					r, g, bl, a := img.At(px, py).RGBA()
					af := float64(a) / 65535
					var v float64
					switch c {
					case 0:
						v = float64(r) / 65535
					case 1:
						v = float64(g) / 65535
					default:
						v = float64(bl) / 65535
					}
					// 透明像素铺白底
					v = v + (1 - af)
					if v > 1 {
						v = 1
					}
					return v
				}
				v := get(x0, y0)*(1-fx)*(1-fy) + get(x1, y0)*fx*(1-fy) +
					get(x0, y1)*(1-fx)*fy + get(x1, y1)*fx*fy
				input[(y*size+x)*3+c] = float32(v)
			}
		}
	}
	inTensor, err := ort.NewTensor(ort.NewShape(1, int64(size), int64(size), 3), input)
	if err != nil {
		return nil, err
	}
	defer inTensor.Destroy()
	outTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 5))
	if err != nil {
		return nil, err
	}
	defer outTensor.Destroy()
	m.mu.Lock()
	err = m.session.Run([]ort.Value{inTensor}, []ort.Value{outTensor})
	m.mu.Unlock()
	if err != nil {
		return nil, err
	}
	out := make([]float64, 5)
	for i, v := range outTensor.GetData() {
		out[i] = float64(v)
	}
	return out, nil
}

func (m *model) classify(data []byte) ([]float64, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	return m.infer(img)
}

type prediction struct {
	ClassName   string  `json:"className"`
	Probability float64 `json:"probability"`
}

func predictions(probs []float64, topk int) []prediction {
	idx := []int{0, 1, 2, 3, 4}
	sort.Slice(idx, func(i, j int) bool { return probs[idx[i]] > probs[idx[j]] })
	if topk <= 0 || topk > 5 {
		topk = 5
	}
	out := make([]prediction, 0, topk)
	for _, i := range idx[:topk] {
		out = append(out, prediction{classNames[i], probs[i]})
	}
	return out
}

func scores(probs []float64) map[string]float64 {
	out := map[string]float64{}
	for i, c := range classes {
		out[c] = probs[i]
	}
	return out
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func auth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if apiKey != "" && r.Header.Get("X-API-Key") != apiKey &&
			r.Header.Get("Authorization") != "Bearer "+apiKey {
			writeJSON(w, 401, map[string]string{"error": "unauthorized"})
			return
		}
		next(w, r)
	}
}

func reqModel(w http.ResponseWriter, r *http.Request) *model {
	m, err := findModel(r.URL.Query().Get("model"))
	if err != nil {
		writeJSON(w, 400, map[string]string{"error": err.Error()})
		return nil
	}
	return m
}

func readImageField(w http.ResponseWriter, r *http.Request) []byte {
	r.Body = http.MaxBytesReader(w, r.Body, 20<<20)
	if err := r.ParseMultipartForm(20 << 20); err == nil {
		f, _, err := r.FormFile("image")
		if err != nil {
			writeJSON(w, 400, map[string]string{"error": "image field required"})
			return nil
		}
		defer f.Close()
		data, err := io.ReadAll(f)
		if err != nil {
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return nil
		}
		return data
	}
	data, _ := io.ReadAll(r.Body)
	if len(data) == 0 {
		writeJSON(w, 400, map[string]string{"error": "image field required"})
		return nil
	}
	return data
}

// logClassify 每次分类打一行日志：接口、模型、五类分数、耗时
var logEnabled = os.Getenv("LOG") != "off" && os.Getenv("LOG") != "false" && os.Getenv("LOG") != "0"

func logClassify(path, modelName string, probs []float64, start time.Time) {
	if !logEnabled {
		return
	}
	log.Printf("%s model=%s drawing=%.3f hentai=%.3f neutral=%.3f porn=%.3f sexy=%.3f %dms",
		path, modelName, probs[0], probs[1], probs[2], probs[3], probs[4], time.Since(start).Milliseconds())
}

func logError(path, modelName string, err error) {
	if logEnabled {
		log.Printf("%s model=%s error=%v", path, modelName, err)
	}
}

func main() {
	libPath := os.Getenv("ONNXRUNTIME_LIB")
	if libPath == "" {
		libPath = "/usr/local/lib/libonnxruntime.so"
	}
	ort.SetSharedLibraryPath(libPath)
	if err := ort.InitializeEnvironment(); err != nil {
		log.Fatal(err)
	}
	defer ort.DestroyEnvironment()

	modelDir := os.Getenv("MODEL_DIR")
	if modelDir == "" {
		modelDir = "model"
	}
	defaultModel = os.Getenv("MODEL")
	if defaultModel == "" {
		defaultModel = "MobileNetV2"
	}
	for _, def := range modelDefs {
		path := filepath.Join(modelDir, def.File)
		session, err := ort.NewDynamicAdvancedSession(path, []string{"input"}, []string{"output"}, nil)
		if err != nil {
			log.Fatalf("load %s (%s): %v", def.Name, path, err)
		}
		defer session.Destroy()
		models[def.Name] = &model{def: def, session: session}
		log.Printf("model loaded: %s (%dx%d)", def.Name, def.Size, def.Size)
	}
	if _, err := findModel(defaultModel); err != nil {
		log.Fatal(err)
	}
	log.Println("default model:", defaultModel)

	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			writeJSON(w, 404, map[string]string{"error": "not found"})
			return
		}
		writeJSON(w, 200, map[string]any{
			"service": "NsfwJS-API", "status": "ok", "defaultModel": defaultModel,
			"models":  []string{"MobileNetV2", "MobileNetV2Mid", "InceptionV3"},
			"classes": classNames,
		})
	})
	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]string{"status": "ok"})
	})
	http.HandleFunc("/models", func(w http.ResponseWriter, r *http.Request) {
		var out []map[string]any
		for _, def := range modelDefs {
			out = append(out, map[string]any{"name": def.Name, "size": def.Size, "default": def.Name == defaultModel})
		}
		writeJSON(w, 200, out)
	})

	// POST /classify：默认返回五类分数对象
	// ?model=MobileNetV2|MobileNetV2Mid|InceptionV3 选模型
	// ?format=predictions&topk=3 返回 NSFWJS classify 的 [{className,probability}]
	http.HandleFunc("/classify", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, 405, map[string]string{"error": "POST only"})
			return
		}
		m := reqModel(w, r)
		if m == nil {
			return
		}
		data := readImageField(w, r)
		if data == nil {
			return
		}
		start := time.Now()
		probs, err := m.classify(data)
		if err != nil {
			logError("/classify", m.def.Name, err)
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return
		}
		logClassify("/classify", m.def.Name, probs, start)
		if r.URL.Query().Get("format") == "predictions" {
			topk, _ := strconv.Atoi(r.URL.Query().Get("topk"))
			writeJSON(w, 200, predictions(probs, topk))
			return
		}
		writeJSON(w, 200, scores(probs))
	}))

	http.HandleFunc("/classify-many", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, 405, map[string]string{"error": "POST only"})
			return
		}
		m := reqModel(w, r)
		if m == nil {
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, 100<<20)
		if err := r.ParseMultipartForm(100 << 20); err != nil {
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return
		}
		var results []any
		for _, fh := range r.MultipartForm.File["images"] {
			f, err := fh.Open()
			if err != nil {
				results = append(results, map[string]string{"error": err.Error()})
				continue
			}
			data, _ := io.ReadAll(f)
			f.Close()
			start := time.Now()
			probs, err := m.classify(data)
			if err == nil {
				logClassify("/classify-many", m.def.Name, probs, start)
			}
			if err != nil {
				results = append(results, map[string]string{"error": err.Error()})
			} else if r.URL.Query().Get("format") == "predictions" {
				topk, _ := strconv.Atoi(r.URL.Query().Get("topk"))
				results = append(results, predictions(probs, topk))
			} else {
				results = append(results, scores(probs))
			}
		}
		writeJSON(w, 200, results)
	}))

	// POST /infer 对应 NSFWJS.infer：返回原始五类输出（logits/概率）与排序预测
	http.HandleFunc("/infer", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, 405, map[string]string{"error": "POST only"})
			return
		}
		m := reqModel(w, r)
		if m == nil {
			return
		}
		data := readImageField(w, r)
		if data == nil {
			return
		}
		start := time.Now()
		probs, err := m.classify(data)
		if err != nil {
			logError("/infer", m.def.Name, err)
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return
		}
		logClassify("/infer", m.def.Name, probs, start)
		writeJSON(w, 200, map[string]any{
			"model": m.def.Name, "classes": classNames,
			"logits": probs, "predictions": predictions(probs, 5),
		})
	}))

	// POST /classify-gif 逐帧分类 GIF，返回每帧五类分数与最高分汇总
	http.HandleFunc("/classify-gif", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, 405, map[string]string{"error": "POST only"})
			return
		}
		m := reqModel(w, r)
		if m == nil {
			return
		}
		data := readImageField(w, r)
		if data == nil {
			return
		}
		g, err := gif.DecodeAll(bytes.NewReader(data))
		if err != nil {
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return
		}
		fps, _ := strconv.Atoi(r.URL.Query().Get("fps"))
		var frames []any
		maxProbs := make([]float64, 5)
		for i, frame := range g.Image {
			if fps > 0 && i > 0 {
				// 按 fps 抽帧：delay 单位 10ms
				elapsed := 0
				for _, d := range g.Delay[:i] {
					elapsed += d * 10
				}
				if elapsed%(1000/fps) > 10 {
					continue
				}
			}
			probs, err := m.infer(frame)
			if err != nil {
				writeJSON(w, 400, map[string]string{"error": err.Error()})
				return
			}
			for j := range probs {
				if probs[j] > maxProbs[j] {
					maxProbs[j] = probs[j]
				}
			}
			frames = append(frames, map[string]any{"index": i, "scores": scores(probs)})
		}
		logClassify("/classify-gif", m.def.Name, maxProbs, time.Now())
		writeJSON(w, 200, map[string]any{
			"model": m.def.Name, "totalFrames": len(g.Image),
			"frames": frames, "max": scores(maxProbs),
		})
	}))

	port := os.Getenv("PORT")
	if port == "" {
		port = "23456"
	}
	fmt.Println("listening on", port)
	log.Fatal(http.ListenAndServe(":"+port, nil))
}
