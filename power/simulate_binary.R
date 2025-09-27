simulate.binary <- function (sample.size,nTrials,base.odds,high.odds,low.odds,random.intercept,random.slope){
  
  # simulates a dataset with nSubs 
  #  
  # Inputs:
  # @param nSubs-> int
  # @param nTrials-> int
  # @param base.odds -> float
  # @param high.odds -> float 
  # @param low.odds -> float 
  #  
  # Returns: 
  # @return df -> dataframe with 3 columns (subject_id,condition,response) 
  
  p.base <- log(base.odds)
  p.high <- log(high.odds)
  p.low  <- log(low.odds)
  
  total.trials <- nTrials*3
  # we constuct a data frame with the design: 
  # everyone has a baseline measurment, and then measurements at random follow-up times
  df <- data.frame(id   = rep(seq(sample.size),each=total.trials),
                   cond = rep(rep(c("Base","High","Low"),each=nTrials),sample.size))
  
  # design matrices for the fixed and random effects
  X <- model.matrix(~ cond, data = df)
  
  
  betas <- c(p.base, p.high, p.low) # fixed effects coefficients
  D11 <- random.intercept # variance of random intercepts
  D22 <- random.slope # variance of random slopes
  
  # we simulate random effects
  b <- cbind(rnorm(sample.size, sd = sqrt(D11)), rnorm(sample.size, sd = sqrt(D22)))
  # linear predictor
  eta_y <- drop(X %*% betas + rowSums( b[df$id, ]))
  # we simulate binary longitudinal data
  df$y <- rbinom(sample.size*total.trials, 1, plogis(eta_y))
  return(df)
}
