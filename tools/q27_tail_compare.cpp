// Compare the first prediction AFTER a tiny prompt piece and four successive
// teacher-forced predictions. No sampled token ever becomes an input.
#include "ie/qwen35_split.hpp"
#include "ie/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <utility>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr unsigned chunk = 256, follow = 4, k = 5;
constexpr std::array<unsigned, 5> attention_widths{2, 3, 7, 8, 16};
constexpr std::array<unsigned, 5> m16_widths{2, 3, 7, 11, 16};
void check(const std::string& error) { if (!error.empty()) throw std::runtime_error(error); }

std::vector<int32_t> document(ie::Tokenizer& tok, unsigned depth) {
    std::vector<int32_t> ids;
    if (tok.add_bos_token() && tok.bos_token_id() >= 0) ids.push_back(tok.bos_token_id());
    for (unsigned i = 0; ids.size() < depth + 128; ++i) {
        auto line = tok.encode("Log " + std::to_string(depth + i) + ": the " +
            (i % 2 ? "amber" : "silver") + " boat crossed marker " + std::to_string((37*i)%101) + ".\n", false);
        if (line.empty()) throw std::runtime_error("empty encoded record");
        ids.insert(ids.end(), line.begin(), line.end());
    }
    return ids;
}

struct Branch {
    const char* name;
    unsigned width;
    // Optional independent setup, then the tiny suffix and follow+1 labels.
    std::vector<int32_t> ids;
};
struct Document { std::vector<int32_t> prefix; std::vector<Branch> branches; };
Document cases(ie::Tokenizer& tok, unsigned depth, bool m16) {
    Document doc{document(tok, depth), {}};
    auto it = doc.prefix.begin() + depth;
    for (unsigned w : (m16 ? m16_widths : attention_widths)) {
        auto end = it + w + follow + 1;
        doc.branches.push_back({"ledger", w, {it, end}});
        it = end;
    }
    doc.prefix.resize(depth);
    auto add = [&](const char* name, unsigned width, const char* text) {
        auto ids = tok.encode(text, false);
        // Setup must use ordinary prefill (>16), and even the longest branch
        // must leave the production planner its 15 rows of padding.
        if (ids.size() <= 16 + width + follow + 1 || ids.size() > 112)
            throw std::runtime_error(std::string("unexpected token count for ") + name);
        doc.branches.push_back({name, width, std::move(ids)});
    };
    add("prose", 3, "\nField note: By the time the tide turned, the bell was silent. Mara found a feather tucked between the pages of the weather journal. She closed the book gently and returned it to the shelf beside the window.");
    add("code", m16 ? 11 : 8, "\n# Merge two ordered event streams; on ties keep the left event first.\ndef first(left, right):\n    if not right or (left and left[0].time <= right[0].time):\n        return left.pop(0)\n    return right.pop(0)\n");
    add("record", 16, R"(
Observation record: the archive uses a nested object for each handwritten label, with uncertain readings kept in order of confidence.
{"station":"orchard","labels":[{"name":"north gate","confidence":0.76},{"name":"stone wall","confidence":0.24}],"review":true})");
    return doc;
}

struct Gate { double kl = 0.001, flip_margin = 0.5; bool control = false, m16 = false; };
struct Summary { unsigned rows=0, flips=0, kl_fail=0, flip_fail=0; double max_abs=0, max_kl=0; };

void compare(const float* a, const std::vector<sycl::half>& b, unsigned depth, unsigned width,
             unsigned step, int32_t target, const char* branch, unsigned setup, const Gate& gate, Summary& sum) {
    const size_t v = b.size();
    std::vector<unsigned> ia(v), ib(v);
    std::iota(ia.begin(), ia.end(), 0u); ib = ia;
    auto rank = [](auto& idx, const auto& row) {
        std::partial_sort(idx.begin(), idx.begin()+k, idx.end(), [&](unsigned x, unsigned y) {
            return float(row[x]) != float(row[y]) ? float(row[x]) > float(row[y]) : x < y;
        });
    };
    rank(ia,a); rank(ib,b);
    double za=0, zb=0, sq=0, mx=0;
    unsigned worst=0;
    for (size_t i=0; i<v; ++i) {
        double d = a[i] - float(b[i]); sq += d*d;
        if (std::abs(d)>mx) { mx=std::abs(d); worst=unsigned(i); }
        za += std::exp(double(a[i])-a[ia[0]]); zb += std::exp(double(float(b[i]))-float(b[ib[0]]));
    }
    double la = a[ia[0]]+std::log(za), lb = float(b[ib[0]])+std::log(zb), kl=0;
    for (size_t i=0; i<v; ++i) kl += std::exp(a[i]-la)*((a[i]-la)-(float(b[i])-lb));
    unsigned ra=1, rb=1;
    for (unsigned i=0; i<v; ++i) {
        ra += a[i]>a[worst] || (a[i]==a[worst] && i<worst);
        rb += float(b[i])>float(b[worst]) || (float(b[i])==float(b[worst]) && i<worst);
    }
    const double ma=a[ia[0]]-a[ia[1]], mb=float(b[ib[0]])-float(b[ib[1]]);
    const bool flip=ia[0]!=ib[0], kfail=kl>gate.kl, ffail=flip && ma>=gate.flip_margin;
    ++sum.rows; sum.flips+=flip; sum.kl_fail+=kfail; sum.flip_fail+=ffail;
    sum.max_abs=std::max(sum.max_abs,mx); sum.max_kl=std::max(sum.max_kl,kl);
    std::printf("case=%s setup=%u max_abs_id=%u rank=%u/%u gap_to_top=%.6g/%.6g top12_margin=%.6g/%.6g kl_fail=%d flip_fail=%d ",
                branch,setup,worst,ra,rb,a[ia[0]]-a[worst],float(b[ib[0]])-float(b[worst]),ma,mb,kfail,ffail);
    std::printf("prefix=%u suffix=%u forced=%u max_abs=%.8g rms=%.8g KL_old_new=%.8g top1_same=%d target=%d target_logp=%.6f/%.6f",
                depth,width,step,mx,std::sqrt(sq/v),kl,ia[0]==ib[0],target,a[target]-la,float(b[target])-lb);
    std::printf(" old_top5="); for (unsigned j=0;j<k;++j) std::printf("%s%u:%.5f",j?",":"",ia[j],a[ia[j]]-la);
    std::printf(" new_top5="); for (unsigned j=0;j<k;++j) std::printf("%s%u:%.5f",j?",":"",ib[j],float(b[ib[j]])-lb);
    std::puts("");
}

// Reset both card shards before EVERY document, independently of pos0==0.
// KV reset makes stale rows unreachable; also erase the backing buffers so even
// a padded read cannot see the last branch of the previous document.
void reset_depth(ie::Qwen35SplitModel& model, ie::DeviceFleet& fleet) {
    model.select_lane(0);
    model.reset_state();
    std::vector<unsigned char> scratch(1u<<20);
    for (unsigned d=0; d<2; ++d) {
        auto& dev=fleet.dev(d); auto& kv=model.kv_cache(d); auto& dn=model.dn_state(d);
        for (unsigned l=0;l<kv.config().n_layers_full;++l)
            if (kv.length(l)!=0) throw std::runtime_error("live KV after depth reset");
        auto bytes=kv.bytes_per_layer()*kv.config().n_layers_full;
        dev.queue().memset(kv.k_ptr(),0,bytes);
        dev.queue().memset(kv.v_ptr(),0,bytes);
        dev.queue().wait_and_throw();
        auto verify_zero = [&](const void* p, size_t n) {
            auto src=static_cast<const unsigned char*>(p);
            while (n) {
                size_t count=std::min(n,scratch.size());
                dev.d2h(scratch.data(),src,count);
                if (std::any_of(scratch.begin(),scratch.begin()+count,[](auto x){return x!=0;}))
                    throw std::runtime_error("nonzero DeltaNet state after depth reset");
                n-=count; src+=count;
            }
        };
        auto layers=dn.config().n_layers_linear;
        verify_zero(dn.state_ptr(),dn.state_elems_per_layer()*layers*sizeof(float));
        verify_zero(dn.conv_state_ptr(),dn.conv_elems_per_layer()*layers*sizeof(sycl::half));
    }
}

Summary arm(bool candidate, ie::GgufReader& g, ie::Qwen35Config& cfg, const std::vector<unsigned>& depths,
         const std::vector<Document>& docs, float* old, const Gate& gate) {
    Summary sum;
    // Each arm starts in a separate process before either selector is first used.
    // Pin both selectors even if the launch shell exported values for a server.
    const bool trial = candidate && !gate.control;
    const char* xmx = gate.m16 || trial ? "1" : "0";
    const char* m16 = gate.m16 && trial ? "1" : "0";
    if (setenv("IE_Q27_TP_TAIL_XMX", xmx, 1) || setenv("IE_Q27_TP_TAIL_M16", m16, 1))
        throw std::runtime_error("cannot set comparison arm");
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    std::fprintf(stderr,"arm=%s TAIL_XMX=%s TAIL_M16=%s ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s\n",
                 candidate ? "candidate" : "baseline", xmx, m16, mask ? mask : "(unset)", selector ? selector : "(unset)");
    ie::DeviceFleet fleet;
    check(fleet.init(2,"B70",true,true));
    if (fleet.size()!=2 || !fleet.shared_ctx() || !fleet.p2p()) throw std::runtime_error("two peer B70 cards required");
    ie::Qwen35SplitModel model;
    model.set_tensor_parallel(true);
    auto plan = ie::LayerPlan::contiguous(cfg.n_transformer_layers(),2);
    check(model.load(fleet,plan,g,cfg,depths.back()+128,false));
    // init_lanes(1,...) is a no-op. Only lane 0 is used; keep the extra lane small.
    check(model.init_lanes(2,64,chunk,0));
    std::vector<sycl::half> row(cfg.dense.vocab);
    auto& head = fleet.dev(model.head_dev());
    auto* const logits = model.logits();  // lane head destination, exactly one FP16 vocab row
    if (!logits) throw std::runtime_error("missing lane head logits");
    const size_t bytes = row.size()*sizeof(row[0]);
    for (size_t doc=0; doc<docs.size(); ++doc) {
        reset_depth(model, fleet);
        const auto& ids = docs[doc].prefix; const unsigned depth = depths[doc];
        for (unsigned pos=0; pos<depth; pos+=chunk)
            check(model.forward_stage(0,0,ids.data()+pos,chunk,pos,nullptr));
        // Appends cannot overwrite KV before depth. Restore its logical lengths
        // and both recurrent buffers on both cards; no second long KV allocation.
        ie::DeltaNetState snap[2];
        for (unsigned d=0; d<2; ++d) {
            auto& live = model.dn_state(d); auto& dev = fleet.dev(d);
            check(snap[d].init(dev,live.config())); check(snap[d].copy_from(dev.queue(),live));
        }
        for (const auto& branch : docs[doc].branches) {
            unsigned width=branch.width, setup=unsigned(branch.ids.size())-width-follow-1;
            const auto* suffix=branch.ids.data()+setup;
            const unsigned pos=depth+setup;
            for (unsigned d=0; d<2; ++d) {
                check(model.dn_state(d).copy_from(fleet.dev(d).queue(),snap[d]));
                auto& kv=model.kv_cache(d);
                for (unsigned l=0;l<kv.config().n_layers_full;++l) kv.set_length(l,depth);
            }
            if (setup) check(model.forward_stage(0,0,branch.ids.data(),setup,depth,nullptr));
            for (unsigned s=0; s<=follow; ++s) {
                // 0xffff is an FP16 quiet NaN. A skipped or partial head write must fail,
                // even if the previous forward produced perfectly plausible finite logits.
                head.queue().memset(logits, 0xff, bytes).wait_and_throw();
                if (!s) check(model.forward_stage(0,0,suffix,width,pos,nullptr));
                else check(model.forward_stage(0,0,suffix+width+s-1,1,pos+width+s-1,nullptr));
                std::fill(row.begin(),row.end(),sycl::half(std::numeric_limits<float>::quiet_NaN()));
                head.d2h(row.data(),logits,bytes);
                for (size_t i=0;i<row.size();++i) {
                    if (!std::isfinite(float(row[i]))) {
                        std::fprintf(stderr,"nonfinite logit: arm=%s case=%s prefix=%u suffix=%u forced=%u vocab_id=%zu\n",
                                     candidate ? "candidate" : "baseline",branch.name,depth,width,s,i);
                        throw std::runtime_error("measured head row not fully finite");
                    }
                    if (!candidate) old[i]=float(row[i]);
                }
                if (candidate) compare(old,row,depth,width,s,suffix[width+s],branch.name,setup,gate,sum);
                old += row.size();
            }
        }
    }
    return sum;
}
} // namespace

int main(int argc, char** argv) try {
    std::string gguf, context="both";
    Gate gate;
    auto usage = [] {
        std::fprintf(stderr,"usage: ie-q27-tail-compare --gguf FILE [--context 8192|32768|both] [--m16] [--control] [--max-kl N] [--flip-margin N]\n"
                            "  default: compare attention off/on with M64; --m16: compare M64/M16 with XMX attention on.\n"
                            "  --control repeats the selected baseline in both arms.\n"); return 2;
    };
    for (int i=1;i<argc;++i) {
        std::string a=argv[i];
        if (a=="--m16") { gate.m16=true; continue; }
        if (a=="--control") { gate.control=true; continue; }
        if (++i>=argc || std::string_view(argv[i]).starts_with("--")) return usage();
        std::string value=argv[i];
        if (a=="--gguf") gguf=value; else if (a=="--context") context=value;
        else if (a=="--max-kl" || a=="--flip-margin") {
            double n;
            auto [end,ec]=std::from_chars(value.data(),value.data()+value.size(),n);
            if (ec!=std::errc() || end!=value.data()+value.size() || !std::isfinite(n) || n<0) return usage();
            (a=="--max-kl" ? gate.kl : gate.flip_margin)=n;
        } else return usage();
    }
    if (gguf.empty() || (context!="8192" && context!="32768" && context!="both")) {
        return usage();
    }
    for (auto key : {"IE_QWEN35_NO_FA2_TILE","IE_QWEN35_FA2_TILE_MINCTX","IE_Q35_XMX_DECODE","IE_Q35_XMX_DECODE_MIN"})
        if (std::getenv(key)) throw std::runtime_error(std::string("unset ")+key+" for the default attention gates");
    if (gate.m16) {
        const char* s8 = std::getenv("IE_QWEN35_S8_PREFILL");
        if (s8 && *s8 && std::atoi(s8)==0) throw std::runtime_error("--m16 requires Q8 matrix prefill");
    }
    ie::GgufReader g; check(g.open(gguf)); ie::Qwen35Config cfg; check(ie::read_qwen35_config(g,cfg));
    ie::Tokenizer tok; check(tok.load_from_gguf(g));
    if (cfg.dense.n_q_heads!=24 || cfg.dense.n_kv_heads!=4 || cfg.dense.head_dim!=256 ||
        cfg.dense.vocab<k || tok.vocab_size()!=cfg.dense.vocab) throw std::runtime_error("expected Q27 TP geometry and matching tokenizer");
    std::vector<unsigned> depths;
    if (context!="32768") depths.push_back(8192);
    if (context!="8192") depths.push_back(32768);
    std::vector<Document> docs;
    size_t rows=0;
    auto validate = [&](const auto& ids) {
        for (auto id : ids) if (id<0 || unsigned(id)>=cfg.dense.vocab) throw std::runtime_error("invalid token ID");
    };
    for (auto depth : depths) {
        docs.push_back(cases(tok,depth,gate.m16));
        validate(docs.back().prefix);
        for (const auto& branch : docs.back().branches) validate(branch.ids);
        rows+=docs.back().branches.size()*(follow+1);
    }
    // The production opt-in is a function-local static. Fork before any fleet or
    // queue exists. Only the baseline logits cross processes, in anonymous RAM.
    size_t bytes=rows*cfg.dense.vocab*sizeof(float);
    auto* old=static_cast<float*>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0));
    if (old==MAP_FAILED) throw std::runtime_error("cannot allocate paired rows");
    pid_t pid=fork();
    if (pid<0) throw std::runtime_error("fork failed");
    if (!pid) {
        try { arm(false,g,cfg,depths,docs,old,gate); } catch (const std::exception& e) { std::fprintf(stderr,"baseline: %s\n",e.what()); _exit(1); }
        _exit(0);
    }
    int status=0; pid_t result;
    do { result=waitpid(pid,&status,0); } while (result<0 && errno==EINTR);
    if (result!=pid || !WIFEXITED(status) || WEXITSTATUS(status)!=0) throw std::runtime_error("baseline did not finish");
    auto sum=arm(true,g,cfg,depths,docs,old,gate);
    munmap(old,bytes);
    bool fail=sum.kl_fail || sum.flip_fail || sum.rows!=rows;
    std::printf("SUMMARY mode=%s top1_same=%u/%u max_abs=%.8g max_kl=%.8g kl_limit=%.8g kl_fail=%u flip_margin=%.8g flip_fail=%u %s\n",
                gate.m16 ? (gate.control ? "xmx:M64/M64" : "xmx:M64/M16") : (gate.control ? "old/old" : "old/new"),sum.rows-sum.flips,sum.rows,sum.max_abs,sum.max_kl,
                gate.kl,sum.kl_fail,gate.flip_margin,sum.flip_fail,fail?"FAIL":"PASS");
    if (std::fflush(stdout) || std::ferror(stdout)) return 1;
    return fail ? 3 : 0;
} catch (const std::exception& e) { std::fprintf(stderr,"ie-q27-tail-compare: %s\n",e.what()); return 1; }
