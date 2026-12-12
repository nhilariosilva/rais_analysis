#include <Rcpp.h>
using namespace Rcpp;

// [[Rcpp::export]]
double Cstat_Est_Cpp(NumericVector& time, NumericVector& Zbeta, NumericVector& delta) {
  double N_pair=0;
  double N_con=0;
  int N=time.size();
  for(int i=0;i<N;i++){
      if(delta(i)==1){
        for(int j=i+1;j<N;j++){
          N_pair++;
          if(Zbeta(i)>Zbeta(j)){
            N_con++;
          } else if(Zbeta(i)==Zbeta(j)){
            N_con+=0.5;
          }
        }
      }
  }
  double C_stat=N_con/N_pair;
  return(C_stat);
}

// [[Rcpp::export]]
double Cstat_Est_T_Cpp(NumericVector& time, NumericVector& start, NumericVector& Zbeta, NumericVector& delta) {
  double N_pair=0;
  double N_con=0;
  int N=time.size();
  for(int i=0;i<N;i++){
      if(delta(i)==1){
        for(int j=i+1;j<N;j++){
          if(start(j) < time(i)){
            N_pair++;
            if(Zbeta(i)>Zbeta(j)){
              N_con++;
            } else if(Zbeta(i)==Zbeta(j)){
              N_con+=0.5;
            }
          }
        }
      }
    }
  double C_stat=N_con/N_pair;
  return(C_stat);
}

// [[Rcpp::export]]
double Cstat_Est_IPW_Cpp(NumericVector& time, NumericVector& start, NumericVector& Zbeta, NumericVector& H_vals, 
                         NumericVector& delta, double tau) {
  double N_pair=0;
  double N_con=0;
  int N=time.size();
  for(int i=0;i<N;i++){
      double w=1/H_vals(i)/H_vals(i);
      if(delta(i)==1 && time(i) > tau){
        for(int j=i+1;j<N;j++){
          if(start(j) < time(i)){
            N_pair+=w;
            if(Zbeta(i)>Zbeta(j)){
              N_con+=w;
            } else if(Zbeta(i)==Zbeta(j)){
              N_con+=0.5*w;
            }
          }
        }
      }
  }
  double C_stat=N_con/N_pair;
  return(C_stat);
}

// [[Rcpp::export]]
double Cstat_Est_IPW2_Cpp(NumericVector& time, NumericVector& start, NumericVector& Zbeta,
                          NumericVector& K_vals, NumericVector& delta, double tau1,double tau2) {
  double N_pair=0;
  double N_con=0;
  int N=time.size();
  for(int i=0;i<N;i++){
    double w=1/K_vals(i)/K_vals(i);
    if(delta(i)==1 && time(i) > tau1 && time(i) < tau2){
      for(int j=i+1;j<N;j++){
        if(start(j) < time(i)){
          N_pair+=w;
          if(Zbeta(i)>Zbeta(j)){
            N_con+=w;
          } else if(Zbeta(i)==Zbeta(j)){
            N_con+=0.5*w;
          }
        }
      }
    }
  }
  double C_stat=N_con/N_pair;
  return(C_stat);
}




