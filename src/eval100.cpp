#include "eval100.h"
#include "bmp_input.h"
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <memory>
#include <new>
#include <strings.h>

namespace eval100 {
namespace {
constexpr unsigned tolerances[] = {0, 1, 2, 5};
struct Stats {
  unsigned done=0, skipped=0, yaw[4]={}, pitch[4]={}, both[4]={};
  double sumYaw=0, sumPitch=0;
  void add(double a, double b) {
    ++done;
    sumYaw+=a; sumPitch+=b;
    for (unsigned i=0;i<4;++i) {
      bool y=a<=tolerances[i], p=b<=tolerances[i];
      yaw[i]+=y; pitch[i]+=p; both[i]+=y && p;
    }
  }
};

void line(const Hooks &h, const char *fmt, ...) {
  char msg[440];
  va_list args;
  va_start(args,fmt);
  vsnprintf(msg,sizeof(msg),fmt,args);
  va_end(args);
  h.log(msg);
}

bool number(const char *&s, double &value) {
  const char *start=s;
  if (*s=='-') ++s;
  if (*s<'0' || *s>'9') return false;
  while (*s>='0' && *s<='9') ++s;
  if (*s=='.') {
    ++s;
    if (*s<'0' || *s>'9') return false;
    while (*s>='0' && *s<='9') ++s;
  }
  char *end=nullptr;
  value=strtod(start,&end);
  return end==s && std::isfinite(value);
}

// Seeded rank per filename keeps the sample independent of FAT directory order.
// Retain only the next 100 names. A new pass after the last rank replaces bad BMPs.
struct Candidate {
  uint64_t key;
  char name[256];
  bool operator<(const Candidate &b) const {
    return key!=b.key ? key<b.key : strcmp(name,b.name)<0;
  }
};
uint64_t rankOf(const char *name, uint32_t seed) {
  uint64_t x=14695981039346656037ULL;
  for (;*name;++name) x=(x^uint8_t(*name))*1099511628211ULL;
  x+=0x9e3779b97f4a7c15ULL+seed;
  x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;
  return x^(x>>31);
}

bool readImage(const char *path, BmpInput &bmp, uint8_t *rgb, const Hooks &h) {
  FILE *file=fopen(path,"rb");
  if (!file) return false;
  bool ok=bmp.open(file);
  for (int y=0;ok && y<224;++y) {
    ok=bmp.readRow(y,rgb+224*3*y);
    h.tick();
  }
  fclose(file);
  return ok;
}
} // namespace

bool labels(const char *name,double &yaw,double &pitch) {
  size_t n=strlen(name);
  if (n<4 || strcasecmp(name+n-4,".bmp") || strncasecmp(name,"yaw",3)) return false;
  const char *s=name+3;
  if (!number(s,yaw) || strncasecmp(s,"_pitch",6)) return false;
  s+=6;
  return number(s,pitch) && !strncasecmp(s,"_roll",5);
}
double angleError(double a,double b) {
  double d=fmod(fabs(a-b),360.0);
  return d>180 ? 360-d : d;
}

bool evaluate(const char *folder,uint32_t seed,uint8_t *rgb,const Hooks &h) {
  std::unique_ptr<Candidate[]> batch(new (std::nothrow) Candidate[target]);
  std::unique_ptr<BmpInput> bmp(new (std::nothrow) BmpInput);
  if (!batch || !bmp || !rgb) { h.log("ERROR no memory for EVAL100"); return false; }
  Stats stats;
  Candidate last={};
  bool first=true, stopped=false, failed=false;
  line(h,"EVAL100 model=%s seed=%lu target=%u",modelName(),(unsigned long)seed,target);
  while (stats.done<target && !stopped && !failed) {
    DIR *dir=opendir(folder);
    if (!dir) { line(h,"ERROR cannot open %s",folder); failed=true; break; }
    unsigned used=0, remaining=0;
    while (auto *entry=readdir(dir)) {
      h.tick();
      if (h.stop()) { stopped=true; break; }
      const char *name=entry->d_name;
      Candidate item;
      double y,p;
      if (strlen(name)>=sizeof(item.name) || !labels(name,y,p)) continue;
      item.key=rankOf(name,seed);
      strcpy(item.name,name);
      if (!first && !(last<item)) continue;
      ++remaining;
      Candidate *heap=batch.get();
      if (used==target) {
        if (!(item<heap[0])) continue;
        std::pop_heap(heap,heap+used);
        --used;
      }
      heap[used++]=item;
      std::push_heap(heap,heap+used);
    }
    closedir(dir);
    if (stopped) break;
    if (first) {
      line(h,"Labeled BMP files=%u",remaining);
      h.log("row,file,true_yaw,true_pitch,pred_yaw,pred_pitch,yaw_error_deg,pitch_error_deg");
    }
    if (!used) break;
    std::sort_heap(batch.get(),batch.get()+used);
    for (unsigned i=0;i<used && stats.done<target;++i) {
      if (h.stop()) { stopped=true; break; }
      auto name=batch[i].name;
      double y,p;
      char path[384];
      int len=snprintf(path,sizeof(path),"%s/%s",folder,name);
      if (len<0 || size_t(len)>=sizeof(path) || !labels(name,y,p) ||
          !readImage(path,*bmp,rgb,h)) {
        line(h,"SKIP unreadable BMP %s",name);
        ++stats.skipped;
        continue;
      }
      if (h.stop()) { stopped=true; break; }
      Prediction pred;
      if (!h.predict(rgb,pred)) {
        line(h,"ERROR inference failed for %s",name);
        failed=true;
        break;
      }
      double dy=angleError(pred.yaw,y), dp=angleError(pred.pitch,p);
      stats.add(dy,dp);
      line(h,"%u,\"%s\",%.10g,%.10g,%d,%d,%.10g,%.10g",
           stats.done,name,y,p,pred.yaw,pred.pitch,dy,dp);
    }
    if (remaining<=used) break;
    last=batch[used-1];
    first=false;
  }
  const char *status=failed?"FAILED":stopped?"STOPPED":stats.done==target?"COMPLETE":"INCOMPLETE";
  line(h,"%s valid=%u/%u skipped=%u seed=%lu",status,stats.done,target,
       stats.skipped,(unsigned long)seed);
  if (!stats.done) return false;
  const double pc=100.0/stats.done;
  for (unsigned i=0;i<4;++i) {
    line(h,"<=%u deg  yaw=%u/%u (%.2f%%)  pitch=%u/%u (%.2f%%)  both=%u/%u (%.2f%%)",
         tolerances[i],stats.yaw[i],stats.done,stats.yaw[i]*pc,stats.pitch[i],stats.done,
         stats.pitch[i]*pc,stats.both[i],stats.done,stats.both[i]*pc);
  }
  line(h,"MAE deg  yaw=%.4f pitch=%.4f",stats.sumYaw/stats.done,stats.sumPitch/stats.done);
  return stats.done==target;
}
}
